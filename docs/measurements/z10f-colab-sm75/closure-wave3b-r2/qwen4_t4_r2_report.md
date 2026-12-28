# Wave 3B-R2 — Colab Tesla T4 SM75 (`Qwen4-35B-A3B` Heterogeneous `ExpertCache`, `NextN` Fix & Retests)

- **Environment:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`) — strictly independent Tesla T4 SM75 measurements, never merged into or labeled as RTX 3050 Ti results.
- **Commit:** `ca3abb8fbc76e074e47fea736e8ed427d5983876` (engine tree `410d7e45308e121ab7ed2023c2aa61338ae548b1`, unmodified upstream GGML `1579b02`, zero `pr33386`).
- **Hardware:** `Tesla T4` (CC `7.5`, `15360 MiB` VRAM, `14913 MiB` free, driver `580.82.07`, `70 W`), 8 logical CPUs, `52214 MiB` RAM, `235.57 GiB` free disk.
- **Run status:** `SESSION_DEAD` mid-`parity_ablation_2048` (`task-1024`, session `zwaan-z10f-qwen4-r2-sm75`, VM vanished ~`1261s` after launch; ALL of retests, `olmoe_q40`, EC sweep, and ALL 3 Stage 1 `ctx` + `llama.cpp` parity checks persisted before drop; `parity_ablation_2048` & `stage2_ngram` did NOT finish).
- **Teardown & CU:** Post-drop live `colab sessions && colab usage` confirmed `Active assignments: 0`, `Usage rate: 0.00/hr` (`host_outcome.json` recorded `session_terminated: false` because the VM had already vanished when `stop` ran). CU: `999.27 -> 998.43 = 0.84 CU` (delayed prior settle: `0.19 CU` `999.46 -> 999.27`; cumulative F1 spend: `6.22 CU`).
- **Disclaimer:** `100 tok/s` is a research target only (not a pass/fail gate). Zero competitor-superiority claims vs Basalt.

## 1. Pre-Flight & `NextN` Trunk Layer Check

- **Pre-flight:** `passed=True` (`MemTotal=50.99 GiB`, `MemAvailable=49.55 GiB`, `disk_free=235.57 GiB`).
- **Trunk layer assertion (`check_trunk_layers`):** **`passed=True`** — `n_layers=40`, `offloaded_layers=40`, `active_cpu_experts_no_cache=320.0` (down from Wave 3B's `41 / 41 / 328.0`!).

## 2. Remaining Wave 3A Retests + Uniform OLMoE `ExpertCache` Regression

| Item | Kind | CPU | GPU (SM75) | Wave 3B -> 3B-R2 | Exact Outcome / Diagnostic |
|---|---|---|---|---|---|
| `qwen2vl_2b_mm` | `mm` | `OK` | `OK` | ENCODE_CRASH -> **OK** | `arch=qwen2vl`, `admission_rej_rc=5`, `media_tokens=400`, `finite=True` (CPU & GPU). |
| `bitnet_i2s` | `gen` | `OK` | `FAIL` | ARCH_UNSUPP -> **CPU OK** | CPU `16.37 dec / 32.75 pp` (`rss=1580.4 MiB, swap_d=0`); GPU fail-closed as designed (`bitnet TQ1_0/TQ2_0 requires CPU execution (n_gpu_layers=0); pinned ggml-cuda 1579b02 lacks ternary matmul kernels`). |
| `modernbert` | `encode` | `LOAD_FAIL` | `LOAD_FAIL` | LOAD_FAIL -> LOAD_FAIL | `bert: invalid encoder metadata dimensions (nl=0, ne=768, nf=0, nh=0, hkv=0, hd=0, nv=50368, nt=181, t=[tokenizer.merges,token_embd.weight,embd_ln.weight,final_norm.weight,enc.0.ln2.weight,enc.0.attn.q.weight,enc.0.attn.k.weight,enc.0.attn.v.weight])` — real HF GGUF uses custom `enc.0.*` schema (`enc.0.ln2/attn.q/k/v.weight`), not upstream `blk.0.*`. |
| `olmoe_q40` (`K==1`) | `ec-reg` | — | `OK` | **OK** | `ec_active=1`, `ec_groups=1`, `ec_cap=256`, `ec_res=60`, `ec_arena_mib=864`, `ec_hr=0.1603`, `promo_B=212,336,640`, `promo_ms=57.039`, `dec=7.41`, `pp=0.72` (`ttft=88668.1 ms` first-touch disk read), `swap_d=0`. |

## 3. Stage 1 — `Qwen4-35B-A3B UD-Q4_K_M` (`32.77 GiB`, Heterogeneous `K=3` `ExpertCache`)

- **Model shards:** `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad` (`23,664,328,800 B` + `11,520,258,240 B`).
- **EC slot sweep (`[0, 512, 1024]` -> selected `1024`, ALL `3/3` groups active, `40/40` layers cached, `0` fallback layers):**

| Requested Slots | Status | `ec_cap` | `ec_arena_mib` | `ec_unused_vram_mib` | `ec_groups` | `ec_hit_rate` | `promo_bytes` | `promo_dma_ms` | Decode (tok/s) |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | `OK` | 6007 | 11272.4 | 1.18 | `3/3` | 0.0883 | 57,835,520 | 27.294 | 3.7343 |
| 512 | `OK` | 512 | 960.6 | 10313.00 | `3/3` | 0.0883 | 57,835,520 | 22.709 | 15.2342 |
| 1024 | `OK` | 1024 | 1921.7 | 9351.90 | `3/3` | 0.0883 | 57,835,520 | 14.967 | 16.1886 |

- **Heterogeneous group layout (`req=1024`, `arena=1921.66 MiB`, `40/40` layers):** g0 (8L, `1,835,008` B/slot, `cap=205`, `arena=358.75 MiB`), g1 (24L, `1,900,544` B/slot, `cap=614`, `arena=1112.88 MiB`), g2 (8L, `2,301,952` B/slot, `cap=205`, `arena=450.04 MiB`).
- **Anomaly noted honestly:** Auto-sized `req=0` (`cap=6007`, `arena=11,272.4 MiB`, `ec_unused_vram_mib=1.18 MiB`) dropped to `3.7343 tok/s` with identical `hits/misses` (`424/4376`) and `promo_dma_ms=27.29 ms` — likely VRAM/allocator headroom pressure or 6007-slot scan overhead (uninvestigated).
- **Critical path timers (`sd_*`):** remained `null` in `z5_native_bench` JSON (`sd_total=null`).

| `ctx` | `pp` | Kind | `n` | Zwaan Dec (tok/s) | Zwaan PP (tok/s) | TTFT (ms) | ITL p50/p95/p99 (ms) | RSS (MiB) | VRAM Δ | `swap_d` | `ec_hr` (last) | `promo_B` / `ms` | `llama.cpp --cpu-moe` Dec / PP / TTFT | Parity vs `llama.cpp` |
|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|---|
| 512 | 64 | cold | 1 | 9.789 | 38.717 | 1653.0 | 95.37/193.59/222.69 | 12840.7 | 4664 | 0 | 0.0497 | 114,589,696 / 36.6 | — | — |
| 512 | 64 | warm | 3 | 10.478 | 50.499 | 1308.7 | 90.66/228.45/311.60 | 13683.4 | 4664 | 0 | 0.3507 | 119,939,072 / 35.6 | 14.327 / 0.686 / 93251.2 ms | `True` (prompts=`True`, prefix=`32`, mm=`None`) |
| 2048 | 256 | cold | 1 | 11.078 | 23.075 | 11094.4 | 95.24/112.90/169.29 | 14665.3 | 4692 | 0 | 0.0625 | 114,589,696 / 60.9 | — | — |
| 2048 | 256 | warm | 3 | 13.353 | 62.428 | 4107.4 | 77.66/94.46/99.06 | 20246.0 | 4692 | 0 | 0.2196 | 119,472,128 / 40.8 | 15.011 / 87.284 / 2932.9 ms | `False` (prompts=`True`, prefix=`2`, mm=`2`) |
| 8192 | 512 | cold | 1 | 13.383 | 36.519 | 14020.0 | 68.18/98.27/159.04 | 15618.1 | 4896 | 0 | 0.0563 | 114,589,696 / 45.3 | — | — |
| 8192 | 512 | warm | 3 | 16.360 | 76.153 | 6738.9 | 58.09/78.27/83.86 | 15820.8 | 4896 | 0 | 0.4157 | 120,406,016 / 36.3 | 13.948 / 150.834 / 3394.5 ms | `False` (prompts=`True`, prefix=`1`, mm=`1`) |

### Per-Trial Warm Progression (`ec_cap=1024`, `ec_res`: `122 -> 184 -> 246`)

- **`ctx=512`:** t0: `6.33 tok/s` (`hr=0.163`, `res=122`, `dma=40.6ms`), t1: `9.70 tok/s` (`hr=0.258`, `res=184`, `dma=38.0ms`), t2: `15.41 tok/s` (`hr=0.351`, `res=246`, `dma=35.6ms`).
- **`ctx=2048`:** t0: `15.52 tok/s` (`hr=0.139`, `res=122`, `dma=42.3ms`), t1: `12.01 tok/s` (`hr=0.203`, `res=184`, `dma=53.5ms`), t2: `12.53 tok/s` (`hr=0.220`, `res=246`, `dma=40.8ms`).
- **`ctx=8192`:** t0: `15.18 tok/s` (`hr=0.208`, `res=122`, `dma=40.3ms`), t1: `16.41 tok/s` (`hr=0.327`, `res=184`, `dma=41.3ms`), t2: `17.49 tok/s` (`hr=0.416`, `res=246`, `dma=36.3ms`).

- **Host vs active CPU load (`ctx=8192` warm trial 2, `hr=0.4157`):** `total_host_expert_bytes=24,771,559,424` B vs estimated `active_cpu_experts_per_token=186.968` / `active_cpu_expert_bytes_per_token=452,293,840` B/tok (down from Wave 3B's `328.0` / `791,412,736` B/tok!).

## 4. Incomplete Sections Due to `SESSION_DEAD`

- **`parity_ablation_2048`:** **NOT_COMPLETED** (VM vanished ~3 polling cycles into `parity_ablation_2048`). Needed to explain `ctx=2048` (`mm=2`) and `ctx=8192` (`mm=1`) residual mismatch vs `llama.cpp --cpu-moe` (`op_offload=1`).
- **`stage2_ngram_eval` (Option B recurrent `zwaan_spec_ngram_*`, `n_seq_max=1`):** **NOT_COMPLETED** (had not started when VM vanished).
- **Recommendation:** A targeted R2-tail run skipping retests, `olmoe_q40`, `ec_sweep`, and `stage1` can complete both `parity_ablation_2048` and `stage2_ngram_eval` in ~12–15 min (~0.35–0.45 CU) if approved.

## 5. Artifacts

- `qwen4_t4_r2_result.json`, `host_outcome.json`, `cu_accounting.json`, `closure_hb.json`, `src_meta.json`.
- Raw `c0_result.json`, `hw_fingerprint.json`, `build_fingerprints.json`, `worker.log`, and `qwen4_t4_r2.log` were unreachable after VM vanished (`SESSION_DEAD`).
