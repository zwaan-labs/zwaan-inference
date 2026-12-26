# Zwaan Native Inference — Z6 Final Performance, Quality & Safety Report

- **Integrated `origin/main` SHA:** `293fc970dea704ac914d0bfaf90a1c95f647404c` (PR `#100` closure commit; base code commit `7b25ce6561a61928050820ffd9e62853007370e4`)
- **Integrated tree SHA:** `be6700881e77d341d9e078c07201e8905cc24934` (base code tree `a73b24776813e853061de9a4460edeca132dcd64`)
- **Report date:** `2026-12-26`
- **Provenance bundle:** [`provenance/`](provenance/) (`23` sanitized JSON/JSONL/text files, `208.2 KiB`, [`SHA256SUMS.txt`](provenance/SHA256SUMS.txt); zero binaries, zero home paths/PII)
- **Public C ABI:** `47` `T zwaan_*` symbols ([`provenance/abi_symbols_47.txt`](provenance/abi_symbols_47.txt)), set-identical (47 symbols, `LC_ALL=C` sorted); `ZERO_LIBLLAMA`, `ZERO_LIBGOMP` on shipping native runtime & CPU plugin
- **Post-merge `main` CI (`7b25ce65`):** `5/5` green — `ci` (`51849258751`), `windows-ci` (`51849258753`), `macos-ci` (`51849258778`: `arm64`, `x86_64`, `Cross-Platform CPU Numerical Parity`), `pr-policy` (`51849258828`), `release-drafter` (`51849258752`)

> [!NOTE]
> All local throughput/latency numbers below are **runtime** claims measured on the single reference laptop documented in §2. Teacher-forced logits, KL divergence, perplexity, and routing overlap are **downstream/numerical** claims. Issue `#96` planner estimates carry `performance_basis: "analytical_estimate_not_measured"` and are never mixed into measured throughput tables.

## 1. Merged Z6 PR Ledger

| PR | Scope | Merged At (UTC) | `main` Commit | Summary |
|---|---|---|---|---|
| `#84` | Z6.1 | `2026-12-23T19:28:07Z` | `ae6900b0` | Adaptive execution, zram-aware admission, routing ring, OLMoE pretokenizer fix |
| `#89` | Z6.2 | `2026-12-25T07:08:06Z` | `6cfc4a04` | Expert residency, split-tier MoE decode, audit closure |
| `#90` | Z6.3 | `2026-12-25T09:30:25Z` | `4ba69c22` | SWA ring KV, fused split-decode, adaptive prefill, ExpertCache prefill reuse |
| `#91` | Z6.4 | `2026-12-25T10:31:50Z` | `341a2c33` | ISA probe, P-core affinity, parallel `CPU_REPACK`, mixed KV dtype, MIT PR `#33386` patch |
| `#92` | Z6.5 | `2026-12-25T11:42:09Z` | `cd05e13b` | Storage-backed PLE row cache, sorted `pread` I/O, hybrid Qwen4 split decode |
| `#95` | Z6.6 | `2026-12-25T18:57:41Z` | `72d65bdb` | Refault-PSI guard, `MADV_COLD` + `MemFree`-gated repack reclaim (A2), hybrid IO zero-clear (`initcheck` `280 -> 0`) |
| `#97` | Telemetry | `2026-12-25T19:44:33Z` | `6b38a646` | Dynamic memory safety floor tracking (`safety_floor.rs`) & `nootxlm` optional extension notes |
| `#98` | Z6.7 | `2026-12-25T20:51:12Z` | `e57ead51` | Zero-patch persistent per-context CPU thread pool (`poll=5`, adaptive `poll=0` at `n >= logical_cores`) |
| `#99` | Issue `#96` | `2026-12-25T21:16:55Z` | `7b25ce65` | Multi-candidate adaptive placement, policy-gated `q8_0` KV candidacy, `bench_report` unification |
| `#100` | Closure | `2026-12-26` | `293fc970` | This report, provenance bundle, sprint summary, and Z7 GO/NO-GO |

## 2. Reference Hardware & Portability Principles

- **CPU:** Intel Core `i5-11300H` (`4` physical / `8` logical cores, AVX-512 / Ice Lake; `libggml-cpu-icelake.so` loaded via `GGML_CPU_ALL_VARIANTS=ON`, `-DGGML_OPENMP=OFF`)
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop (`4096 MiB` nominal / `3792.56 MiB` CUDA-visible, `3784 MiB` free at idle `10 MiB`, SM `8.6`)
- **Memory & Storage:** `31.12 GiB` DDR4 (`~36.7 GB/s` measured L3-exceeding read), SATA SSD (`btrfs zstd:3`)
- **OS & VM settings (never mutated by Zwaan or harnesses):** Linux `7.3.9-zen1-1-zen`, `vm.swappiness=100`, MGLRU `0x0007`, `4 GiB` `/dev/zram0` (priority `100`), `512 MiB` `/swap/swapfile` (priority `-1`)
- **Toolchain disclosure:** Local GPU runs used **CUDA `13.5.79`** (`-DGGML_OPENMP=OFF`), while release CI builds target **CUDA `12.8`** (Windows MSVC + CUDA `12.8` dry-run ZIP and Linux wheels verified in CI).
- **Competitor reference:** Pinned `llama.cpp` `1579b02545274244eb159d204218d8dfab37baf0` (isolated plugin copy; vanilla reference tree untouched).
- **Cold-load disclosure:** "Cold" runs below are **fresh-process cold** (or user-space `posix_fadvise(DONTNEED)` on the model file only) — **not** reboot-cold. No `drop_caches` or `sysctl` mutations were executed.
- **No hardcoded machine constants:** Runtime admission, memory safety floors (`clamp(6% effective_total_ram, 256 MiB, 2048 MiB)`, `swap_total / 8`, discrete `vram_reserve_bytes`), thread resolution, and candidate planning derive dynamically from live hardware/cgroup/VRAM probes across Linux, Windows, and macOS (CUDA/ROCm/Vulkan/Metal/CPU).

### Model Provenance ([`provenance/model_sha256.txt`](provenance/model_sha256.txt))

| Model | SHA-256 (prefix) | Size / Role |
|---|---|---|
| `gemma-4-26B_q4_0-it.gguf` | `3eca3b8f6d7baf21...` | `13.45 GiB` MoE (`262,144` vocab, `hd=512` global) |
| `Qwen4-35B-A3B-Q4_K_M-00001..00003.gguf` | `3541f3a4...`, `5adee87d...`, `70d8ede7...` | `30.64 GiB` hybrid GDN+QSA+PLE MoE (`248,320` vocab) |
| `olmoe-1b-7b-0924-instruct-q2_k.gguf` | `30a594dcb82aedfa...` | `2.39 GiB` MoE (`50,304` vocab, `n_ctx_train=4096`) |
| `gemma-4-E4B-it-Q4_K_M.gguf` | `85a896a047553e84...` | Dense + PLE regression (`42` layers, `hd=512`) |
| `Qwen3.5-0.8B-Q4_0.gguf` | `57d1997790d82e4a...` | Hybrid GDN+Attn dense regression (`248,320` vocab) |
| `qwen2.5-0.5b-instruct-q4_0.gguf` | `7671c0c304e6ce5a...` | Full-attention dense regression (`151,936` vocab) |

## 3. Z6.6 Baseline Matrix vs `llama.cpp` (`1579b02`)

*Z6.6 stabilization runs below executed with `-DGGML_OPENMP=OFF` and `tp=NULL` (pre-Z6.7 thread pool). See §4 for Z6.7 persistent thread pool gains.*

### 3.1 `Gemma-4-26B Q4_0` — `nootxlm` Alternating (`6` sessions `Z,R,Z,R,Z,R`, `ctx=2048`, `f16`, `gen=256`)

| Engine | OK | First Start Med (s) | Load Med (s) | P2 Span Med (tok/s) | P2 Warm Med | P2 PP Med | ITL p50/p95/p99 (ms) | Peak RSS Max (MiB) | Peak VRAM Raw (MiB) | Min Free VRAM | Swap Delta Max | `libgomp` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Zwaan Z6.6** (`b644977`) | `6/6` | `45.04` | `20.66` | **`23.756`** (`+24.5%`) | `23.286` | **`46.57`** | `41.3 / 47.3 / 54.1` | `17,028.0` | `3,430` | `364` | `2,218.8` | **no** |
| **Zwaan Z6.6 A2** (`stab_gates`) | `6/6` (`5/6` `ec=1/393`) | — | — | **`26.249`** (`+31.5%` vs its own `R.span_med=19.955` in unbundled `stab_gates/gemma26_nootxlm_summary.json`) | — | — | — | — | — | — | — | **no** |
| `llama.cpp 1579b02` (`R`) | `6/6` | `2.31` | `10.44` | `19.081` | `0.0` | `37.11` | `52.5 / 56.7 / 59.3` | `14,620.2` | `2,624` | `1,170` | `0.0` | yes |

- **`fresh_untouched_eval.txt` (`ctx=512, gen=256, ov=0.08, b644977`):** `f16` (`ec=460`, `2` trials): span med `30.90 / 30.51`, warm med `32.12 / 31.63` (`swap_d=1,879 / 1,963 MiB`); `q8_mix` (`ec=473`): span med `30.54`, warm med `31.50` (`swap_d=1,926 MiB`; one `q8_0` trial had `ec=0 host_pressure_critical` at `20.89`).
- **Isolated `PR #33386` CPU patch A/B (`ec=0` apples-to-apples, [`provenance/gemma26_pr33386_ab.jsonl`](provenance/gemma26_pr33386_ab.jsonl)):** `ab_pr33386_r2` (`ec=0`) **`20.51 t/s`** vs `ab_base_r1/r2` (`ec=0`) `17.95 / 18.79` (mean `18.37`) = **`+11.6%`** (`ab_pr33386_r1` admitted `ec=433` at `24.95`, excluded from CPU-only delta).

### 3.2 `Gemma-4-26B` Context & Prefill Sweep (`n_ctx` separated from `pp`, [`provenance/gemma26_sweep_compact.jsonl`](provenance/gemma26_sweep_compact.jsonl))

| Config (`n_ctx`, `pp`) | Zwaan `ec_cap` | Zwaan KV (MiB) | Zwaan PP (tok/s) | Zwaan Decode All / Span | `llama.cpp 1579b02` PP / Span |
|---|---|---|---|---|---|
| `512` / `64` | `0` | `63.4` | `13.1` | `18.76 / 20.51` | `31.7 / 19.94` |
| `2048` / `512` | `0` | `199.6` | `52.6` | `18.12 / 19.04` | `42.2 / 19.80` |
| `4096` / `512` | `0` | `239.6` | `44.0` | `16.91 / 20.62` | `28.6 / 21.00` |
| `8192` / `2048` | `397` | `319.6` | `68.2` | `21.46 / 23.11` | **OOM at `c8192_p512`** |
| `16384` / `4096` | `348` | `479.6` | `70.4` | `20.78 / 22.47` | OOM |
| `32768` / `4096` | `252` | `799.6` | **`70.6`** | `19.85 / 21.20` | OOM |

All `19/19` Zwaan sweep points passed up to `32K` context (`pp=4096`), while `llama.cpp` OOM'd at `8K`.

### 3.3 `Qwen4-35B-A3B Q4_K_M` (`StorageBacked` `rp=0` + `MoESplitHybridExecutor`, [`provenance/qwen4_sweep_compact.jsonl`](provenance/qwen4_sweep_compact.jsonl))

| Arm (`n_ctx`, `pp`, `n_gen`) | `hs` | `qsa` | `ec_cap` | PLE hit/miss | PP (tok/s) | Decode All (tok/s) | Peak RSS (MiB) | Disk Read (MiB) | `majflt` | Swap Delta (MiB) | Min Free VRAM (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Z5 baseline (ref) | `0` | `0` | — | — | — | `0.53` | — | — | `4,123,078` | — | — |
| `mono rp=0` (`2048/64/32`, cold) | `0` | `0` | — | `96 / 1424` | `0.88` | `0.53` | `7,711.6` | `31,176.6` | `35,106` | `24.4` | `748` |
| `hs rp=0` (`512/64/32`) | `1` | `0` | `173` | `160 / 1360` | `1.51` | `3.84` | `8,606.1` | `12,342.5` | `17,834` | `841.4` | `466` |
| `hs rp=0` (`2048/64/32`) | `1` | `0` | `158` | `160 / 1360` | `43.03` | **`15.13`** | **`8,842.2`** | `1,155.1` | `323` | `0.0` | `462` |
| `hs rp=0` (`2048/512/16`) | `1` | `0` | `158` | `240 / 8192` | `37.97` | `12.25` | `12,610.3` | `2,367.9` | `4,621` | `0.0` | `434` |
| `hs rp=0` (`4096/64/32`) | `1` | `1` | `178` | `160 / 1360` | `43.05` | `8.14` | `9,057.6` | `10.7` | `5` | `0.0` | `144` |
| `hs rp=0` (`4096/512/16`, warm) | `1` | `1` | `178` | `240 / 8192` | **`133.87`** | `12.80` | `12,723.4` | **`4.9`** | `1` | `0.0` | `230` |
| `hs rp=0` (`8192/64/16`) | `1` | `1` | `113` | `8 / 1256` | `44.65` | `10.41` | `8,517.5` | `4.9` | `0` | `0.0` | `250` |
| `hs rp=0` (`16384/64/16`) | `0` | `1` | `0` | `16 / 1248` | `46.65` | `9.74` | `8,558.0` | `11.7` | `18` | `0.0` | `218` |
| `hs rp=0` (`32768/64`) | — | — | — | — | — | **OOM** | `2,824.5` | `0.0` | `0` | `0.0` | `10` |
| `llama.cpp 1579b02` (`2048/64/32`) | — | — | — | — | `46.34` | `16.25` | `10,776.2` | `589.7` | `81` | `0.0` | `418` |

- Against Z5 (`0.53 tok/s`), Z6.5/Z6.6 reaches **`15.13 tok/s`** (`28.5×`; Z6.7 reaches **`16.10 tok/s`**, `30.4×` warm) and cuts peak RSS by **`1,934.0 MiB` (`1.89 GiB`)** vs `llama.cpp 1579b02` (`8,842.2` vs `10,776.2 MiB`), with warm `c4096_p512` reading only `4.89 MiB` from SSD (`120.6×` less than `llama.cpp` `c2048`'s `589.65 MiB`; `c2048` itself read `1,155.1 MiB` on partial cache warmth, honestly distinguished).
- `c32768_p64` fails honestly with CUDA OOM (`failed to allocate CUDA0 buffer of size 154648960`).

### 3.4 `OLMoE-1B-7B Q2_K` & Dense Regressions ([`olmoe_nootxlm_gpu_summary.json`](provenance/olmoe_nootxlm_gpu_summary.json), [`olmoe_sweep_compact.jsonl`](provenance/olmoe_sweep_compact.jsonl), [`dense_regressions_compact.jsonl`](provenance/dense_regressions_compact.jsonl))

- **`OLMoE-1B-7B` GPU `nootxlm` (`6` sessions, `ctx=2048`):** Zwaan **`205.515`** span / `203.274` warm / `564.58` pp (`rss=2,682.5 MiB`, `vram=2,894 MiB`, `load=0.961s`) vs `llama.cpp` `204.103` span / `201.933` warm / `841.66` pp (`rss=2,868.9 MiB`, `vram=2,920 MiB`). Sweep `p512`: `2,265.7–2,305.2` pp (`208.5–209.7` dec at `p64`). `moe-cpu` (`c512_p64`): `ec=off` `50.08` -> `ec=lfu (1024)` **`184.80`** dec all / `195.12` span (`3.69×`).
- **`Gemma-4-E4B Q4_K_M` (`512..8K`):** `StorageBacked` `13.99–14.03` dec (`4.23` cold `c512`; `pp=142.1` at `p512`, `rss=2,817–2,953 MiB`) vs `RamResident` `13.65–14.20` dec (`pp=139.7`, `rss=2,322–2,420 MiB`).
- **`Qwen3.5-0.8B Q4_0` (`512..16K`, GPU):** `166.84–169.37` dec (`p64`), `5,700.8` pp (`p512`), `rss=696–934 MiB`, `swap_d=0.0`.
- **`Qwen2.5-0.5B-Instruct Q4_0` (`512..16K`):** GPU `333.86–336.37` dec (`p64`), `6,876.7` pp (`p512`). CPU (`c2048_p512`): `pr33386` `57.64` / `base` `57.43` / `llama` `54.39` (`p64`: `64.30 / 67.43 / 69.56`).

## 4. Z6.7 Zero-Patch Persistent CPU Thread Pool (`#98`)

Root-cause attribution from Study B (`#182`) showed the entire Z6.2 vs Z6.6 `Gemma-4-26B` gap was `-DGGML_OPENMP=OFF` vs `ON` (`B4` `33.31/35.61` vs `B5_rp0` `28.42/30.03`, `+17.2%/+18.6%`), caused by disposable `pthread_create`/`pthread_join` spawns (~`90–120×`/token). Z6.7 wired a **zero-GGML-patch** per-context persistent `ggml_threadpool_t` (resolved via `ggml_backend_reg_get_proc_address`, `GGML_SCHED_PRIO_NORMAL`, `strict_cpu=false` P-core `cpumask`, outer-eval `ScopedThreadpoolPause`), keeping `-DGGML_OPENMP=OFF` and **zero `libgomp`**.

### 4.1 `ZWAAN_CPU_TP_POLL` A/B (`Gemma-4-26B rp=0 ec=lfu`, `ec_cap=400`, [`z67_poll_ab.jsonl`](provenance/z67_poll_ab.jsonl), [`z67_gemma_repeat.jsonl`](provenance/z67_gemma_repeat.jsonl))

| `poll` | Span Mean / Med (tok/s) | Warm Mean / Med | ITL p50 / p99 (ms) | `sd_cpu_miss_ms` | `nvcsw` | `majflt` | Notes |
|---|---|---|---|---|---|---|---|
| `0` (2 runs) | `30.41/30.86`, `29.53/30.67` | `31.64`, `30.89` | `32.6/132.3`, `33.5/182.0` | `17,701 / 19,238` | `105k–109k` | `3282 / 982` | High wake/switch overhead |
| **`5` (locked, 3 clean)** | **`33.34/33.71`, `33.02/33.48`, `32.97/33.04`** | **`34.42 / 33.93 / 34.09`** | **`29.9–30.1 / 42.5–46.1`** | **`14,273–14,483`** | `22.6k–23.6k` | `0 / 22 / 0` | Winner; beats `0`, `10`, `50` |
| `10` (2 runs) | `32.97/32.70`, `32.91/33.27` | `34.02`, `34.05` | `30.1–30.3 / 41.5–43.2` | `14,474–14,490` | `22.5k–23.7k` | `0 / 0` | Higher spin |
| `50` (1 run) | `32.78/32.51` | `33.58` | `30.17 / 60.16` | `14,658` | `22.3k` | `0` | Worst tail among nonzero |

### 4.2 Matched 3-Way (`T0` `OMP=OFF tp=NULL` vs `T2pr` `OMP=ON libgomp` vs `TP` `OMP=OFF poll=5`) ([`z67_matched_main.jsonl`](provenance/z67_matched_main.jsonl), [`z67_sweep.jsonl`](provenance/z67_sweep.jsonl), [`z67_dense.jsonl`](provenance/z67_dense.jsonl), [`z67_t8_pp512_ab.jsonl`](provenance/z67_t8_pp512_ab.jsonl))

- **`Gemma-4-26B rp=0 ec=lfu` (`ec_cap=400, hit=0.4085`):** `T0` `24.76–24.95` (mean `24.855`, `cpu_miss 21.6–21.8s`) | `T2pr` `31.01–31.39` (mean `31.200`, `15.7–16.0s`) | **`TP` `32.97–33.34` span (mean `33.110`) / `33.93–34.42` warm (`14.3–14.5s`) — `+33.2%` mean vs `T0` (`+33.6%` max/max), `+6.1%` mean vs GCC `libgomp` (`+6.2%` max/max)**.
- **`OLMoE moe-cpu`:** `T0` `49.67/52.64` | `T2pr` `59.81/59.35` | **`TP` `63.79/64.57` (`+28.4%` vs `T0`, `+6.7%` vs `T2pr`, `p50=15.37 ms`)**. `OLMoE gpu`: flat `208.19–208.48`.
- **`Qwen4-35B-A3B` warm (`rp=0, ec=off, hs=0, gen=64`):** `T0` `8.39` (`majflt=312, sw_d=58.8M`) | `T2pr` `16.60` (`majflt=89`) | **`TP` `16.10` (`pp=33.6, nvcsw=17.4k, majflt=5, sw_d=0.0`)**.
- **`Gemma-4-E4B` (`gpu`):** `T0` `44.38 (pp 184.1, p99 86.6)` -> **`TP` `49.98 (pp 763.2, p99 21.55, +12.6%)`**. `Qwen3.5-0.8B`: `168.54 -> 168.46`. `Qwen2.5-0.5B`: `329.59 -> 334.55`.
- **Adaptive `poll=0` at `n >= logical_cores` (`t=8`):** eliminated the initial `t=8` `poll=5` oversubscription cliff (`7.48 t/s, p99=3,201 ms`) to **`19.20 / 19.04 t/s, p99=129.68 ms`** (`g26_t8_TP_auto_unset_v2`); `pp=512 (4/8)`: **`44.2 tok/s`** (vs `T0` `43.2`).
- **Bit-exact parity (`T0` vs `TP`, [`z67_parity.jsonl`](provenance/z67_parity.jsonl), single-position `n_pos=1`):** `max_abs=0.0, rms=0.0, cosine=1.0, kl=0.0, top1=1.0, top5=5.0/5` across **all 6 models** (separate multi-position `n_pos=32` suites appear in `quality_results.jsonl`, `issue96_q8_kl_ppl.jsonl`, `olmoe_ppl`, and `q05_ppl`).
- **Honest disclosures:** (a) `rp=1` `TP` vs `T2pr` was **unmatched** (`ec_cap=0` vs `460` under residual host swap `2,737–3,601 MiB`, though `rp1_TP` beat matched `ec_cap=0` `rp1_T0` `25.87` vs `20.01`, `+29.3%`); (b) `g26_rp0_lfu_TP_t4` in `matched_main.jsonl` had a transient prompt-1 spike (`p1=10.41, p99=597.6 ms, temp_peak=97°C`, not reproduced in the `3` clean `poll=5` repeats); (c) `eff_n >= topo.logical_cores` also sets `poll=0` on flat/non-SMT CPUs when `n_threads == logical_cores`.

## 5. Memory Safety Floors & Repack Trade-Off Validation (`#97`, Integrated `7b25ce65`)

Artifacts: [`provenance/repack_tradeoff.jsonl`](provenance/repack_tradeoff.jsonl), [`provenance/suite1_extras.jsonl`](provenance/suite1_extras.jsonl). Harness: `z67_nootxlm_zwaan`, `Gemma-4-26B`, `ZWAAN_CPU_TP_POLL=5`, A2 reclaim active, `eval_3p.txt`, `ctx=512`, `gen=128`, `f16`, `ov=0.08`, zero OS `sysctl`/swappiness/MGLRU edits. Configured floors on this host: `host_available_floor_bytes=1,912.1 MiB` (`runtime_enforced`), `swap_free_floor_bytes=576.0 MiB` (`runtime_enforced`), `vram_free_floor_bytes=256.0 MiB` (`runtime_enforced`), `readiness_timeout_ms=60,000 ms` (`benchmark_observational`).

> **Note:** `adaptive_default` omits `--cpu-repack`; because `ZWAAN_CPU_REPACK` defaults to unset (`repack_skipped_reason="not_requested"` in `zwaan_repack_loader.cpp:199-204`), it matches `repack_off`. All `repack_on_a2` runs had `ec_cap=460` or `0` vs `repack_off`'s `400` and are flagged `ec_cap_unmatched_vs_off=true`.

| Condition | Strategy | Run | OK | Load (s) | Span Mean | `ec_cap` (UM?) | `repack_anon` (MiB) | `fadv` (MiB) | Swap Delta (MiB) | `majflt` | Read (GB) | `psi_full` | Floors (`h,s,v,r`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `normal` | `repack_off` | 1 | T | `1.61` | `24.62` | `400` (F) | `0` | `0` | `0.0` | `140` | `0.05` | `0.00` | `P,P,P,P` |
| `normal` | `repack_on_a2` | 1 | T | `31.63` | `32.83` | `460` (**T**) | `12,251.2` | `0` | `1,408.8` | `133,011` | `13.16` | `15.08` | `P,P,P,P` |
| `normal` | `adaptive_default` | 1 | T | `17.14` | `28.16` | `400` (F) | `0` | `0` | `0.0` | `6,176` | `10.86` | `10.14` | `P,P,P,P` |
| `warm_cache` | `repack_off` | 1 | T | `1.64` | `30.96` | `400` (F) | `0` | `0` | `0.0` | `0` | `0.00` | `0.11` | `P,P,P,P` |
| `warm_cache` | `repack_on_a2` | 1 | T | `17.47` | `35.23` | `460` (**T**) | `12,251.2` | `680.6` | `162.8` | `967` | `8.10` | `2.34` | `P,P,P,P` |
| `warm_cache` | `adaptive_default` | 1 | T | `1.63` | `31.24` | `400` (F) | `0` | `0` | `0.0` | `51` | `0.10` | `0.03` | `P,P,P,P` |
| `cold_fadvise` | `repack_off` | 1 | T | `21.77` | `27.62` | `400` (F) | `0` | `0` | `0.0` | `6,296` | `14.42` | `0.00` | `P,P,P,P` |
| `cold_fadvise` | `repack_on_a2` | 1 | **F** | *abort* | — | — | — | — | **`2,507.4`** | `236` | `10.72` | `19.43` | `P,B,P,U` |
| `cold_fadvise` | `adaptive_default` | 1 | T | `25.20` | `27.73` | `400` (F) | `0` | `0` | `0.0` | `6,467` | `14.67` | `15.50` | `P,P,P,P` |
| `seq3` | `repack_off` | 1–3 | T | `5.01/1.62/1.63` | `30.61/31.27/30.86` | `400` (F) | `0` | `0` | `0.0` | `114/0/0` | `1.43/0/0` | `0.54/0.21/0` | `P,P,P,P` |
| `seq3` | `repack_on_a2` | 1 | T | `16.87` | `23.51` | `0` (**T**) | `12,251.2` | `2,586.3` | `1,884.9` | `553,908` | `4.61` | `41.66` | `P,P,P,P` |
| `seq3` | `repack_on_a2` | 2 | T | `95.30` | `29.80` | `460` (**T**) | `12,251.2` | `7,759.0` | `2,006.4` | `681,847` | `30.65` | `32.24` | `P,B,P,B` |
| `seq3` | `repack_on_a2` | 3 | T | `72.61` | `35.08` | `460` (**T**) | `12,251.2` | `7,759.0` | `2,363.2` | `349,036` | `22.65` | `26.12` | `P,B,P,B` |
| `seq3` | `adaptive_default` | 1–3 | T | `5.45/1.62/1.62` | `29.59/30.91/30.44` | `400` (F) | `0` | `0` | `0.0` | `4,548/0/0` | `6.22/0/0` | `0.52/0/0` | `P,P,P,P` |
| `high_pressure` | `repack_off` | 1 | T | `17.79` | `28.38` | `400` (F) | `0` | `0` | `2,133.5` | `2,419` | `6.01` | `17.53` | `P,B,P,P` |
| `high_pressure` | `repack_on_a2` | 1 | T | `126.60` | `33.99` | `460` (**T**) | `12,251.2` | `11,298.2` | `1,622.3` | `77,697` | `32.15` | `28.16` | `P,B,P,B` |
| `high_pressure` | `adaptive_default` | 1 | T | `35.68` | `14.76` | `400` (F) | `0` | `0` | `2,236.4` | `35,846` | `59.61` | `9.87` | `P,B,P,P` |

- **Watchdog abort detail (`cold_fadvise:repack_on_a2`):** `swap_delta_mib=2507.4>=2500.0`, `swap_free_floor_bytes` `BREACH` (`23` samples / `3,048 ms`, `observed_min=26.3 MiB`, `peak_swap=4,581.7 MiB`, `peak_anon=6,541.6 MiB`), `readiness_timeout_ms: UNAVAILABLE`.
- **Telemetry overhead (`100 ms` discrete polling, outside decode hot path; sub-interval dips may go unobserved):** unsampled mean `31.68 t/s` (`31.88 / 31.47`, `wall=23.86s` r1 [`load=5.613s`] / `17.464s` r2) vs sampled `31.08 t/s` (`31.42 / 30.74`, **`-1.90%`**, `wall=17.470s / 17.828s`, `sampler_cpu=269–282 ms`, `loop p50=21.6–21.7 ms`).
- **Repack parity (`rp1_a2` vs `rp0`, `262,144` vocab, `n_pos=1`):** `cos=0.999072, kl=0.000392, rms=0.3441, max_abs=1.6652, top1=1.0, top5_overlap=5.0/5`.
- **Verdict:** Repacking is a hardware/memory-pressure trade-off (`+13.8%` unmatched warm decode peak vs `10×–58×` slower readiness, swap breaches, and abort under cold load). Keeping `ZWAAN_CPU_REPACK` **default OFF** on constrained 31 GiB hosts is strongly justified.

### 5.1 Stabilization A2 / Rejected A3 Disclosures

- **Study A/B (`#182`, `b644977` vs A1 vs A2):** `A0` (`b644977`) admitted `ec=1/490` only `3/5` (`load=3.56–66.77s`, `swap_d` up to `2,286.4 MiB`, `swap_pk=4,608 MiB`); `A1` (`MADV_COLD`) hit `5/5` (`swap_d=0.5–330.7 MiB`, `r5_post_R dma=6,657.8 ms`); **`A2` (`A1 + MemFree<evict_reserve fadvise`, shipped in `#95`)** achieved **`9/9` consecutive `swap_d=0.0 MiB` runs** (`5/5` Study A + `4/4` Study B) when `free_before >= ~12.7 GiB`.
- **A2 hot file-cache limits:** On `ece5f69_fresh2` (starting at `swap0=2,904 MiB`), `f16` still saw `swap_d=39.34 MiB` (`load=22.35s`) and `q8_0` saw `swap_d=1,703.39 MiB` (`swap_pk=4,607.99 MiB`, `load=57.62s`); under heavy `buff/cache` or `8 GiB` balloon (table above), MGLRU still swaps anon pages.
- **Rejected A3 (`948a9c8`, reverted before PR `#95`):** Aggressive `remaining_repack_bytes` + `gpu_list` reclaim evicted up to `9,392 MiB`, triggered `43.5 GiB` SSD reads, `51,278 ms` promo DMA (`fresh_t1_q8_0`, `load=83.66s`), `20,125 ms` DMA (`fresh_t2_f16`, `load=81.57s`), and `load=86.49s` (`majflt=742,143`) on `noot s1 Z`, while still hitting `swap_d=1,586–2,112 MiB` and `ec=0` on `2/4` runs. Rightly reverted in favor of A2.

## 6. Issue `#96` — Adaptive Placement & `bench_report` Unification (`#99`)

PR `#99` replaced single-`(ctx, kv)` placement with a shared bounded multi-candidate planner (`planner/candidates.rs`) used by both `plan_native_placement` and `plan_adaptive_execution`, plus `bench_report/native.rs` unification and `PlanExplainability` (`performance_basis: "analytical_estimate_not_measured"`). `f16` remains default under `quality_mode="exact"`; `q8_0` is policy-gated (`balanced_kv`/`fast_k`, `FA != off`, `hd % 32 == 0`, `max_head_dim <= 256`); `q4_0` remains explicit opt-in only (`#37`).

- **Synthetic regression matrix & community fixture:** `128 passed, 0 failed, 7 ignored` (incl. `4–48 GB` VRAM tiers, UMA, CPU-only, hybrid iGPU+dGPU, D3cold refusal, wide-head `hd=512`, utility-band `>=2K` guard, determinism, and `@Alias4D`'s Windows `qwen35` community hardware fixture — explicitly labeled non-throughput-guarantee).

### 6.1 Live RTX 3050 Ti Validation ([`issue96_plan_bench_parity.jsonl`](provenance/issue96_plan_bench_parity.jsonl), [`issue96_q8_kl_ppl.jsonl`](provenance/issue96_q8_kl_ppl.jsonl), [`issue96_ctx_scaling.jsonl`](provenance/issue96_ctx_scaling.jsonl))

- **`zwaan plan --json` vs `zwaan bench --share --json` (`exact` & `balanced_kv`):**
  - `Qwen3.5-0.8B` & `Qwen2.5-0.5B`: **EXACT MATCH** (`full_gpu, 25, 32768, f16`; `balanced_kv` `rejected_count 6 -> 13`; `safety_floors` `host/swap/vram PASS`, `readiness UNAVAILABLE`; `164.5/168.2` & `295.2/317.7` dec).
  - `Gemma-4-E4B`: **Wide-head guard verified live** (`"auto q8_0 KV excluded: max head_dim=512 exceeds 256"` -> stays `f16`). Honest `plan` vs `bench` delta: `plan` chose `partial_gpu 27/42` (`3,783.1 MiB` free pre-init, `full_gpu_feasible=true` at `512/1024`) vs `bench` `partial_gpu 25/42` (`3,695.2 MiB` free after CUDA context init = **`-87.9 MiB`**, `full_gpu_feasible=false`; measured `15.94 dec / 252.9 pp` vs analytical `18.35 / 233.98`; `-87.9 MiB` and analytical estimates come from unbundled raw `issue96_live/bench_gemma4_e4b_exact.json`, not `issue96_plan_bench_parity.jsonl`).
  - `OLMoE-1B-7B`: `plan` returns `hetero_moe, 99, 4096, f16`; `bench --share` (`native_inprocess`) fails closed with `Unsupported: MoE CPU offload / regex tensor overrides are unsupported in G3 dense native runtime`.
- **Teacher-forced KL & PPL (`f16` vs `q8_0`, `4×512`, `32` TF pos, `fa=1`, `kv_promoted_f16=0`):**
  - `Qwen3.5-0.8B` (`248,320` vocab): `f16` `ppl=24.9547 (24.0 MiB)` vs `q8_0` `24.9234 (13.02 MiB, -45.8%)`; `cos=0.999772 (min 0.999475), kl_mean=0.001101, rms=0.0631, max_abs=0.4335, top1=0.96875, top5=4.97/5`.
  - `Qwen2.5-0.5B` (`151,936` vocab): `f16` `ppl=27.5966 (24.0 MiB)` vs `q8_0` `28.6690 (12.79 MiB, -46.7%, +3.89% PPL)`; `cos=0.994934 (min 0.975293), kl_mean=0.021148, max_kl=0.1636, rms=0.2478, max_abs=2.3670, top1=0.90625, top5=4.59/5`.
- **Exact prompt-length context scaling (`512 / 2048 / 4096 / 8192` exact corpus tokens, `gen=64`, `hit_eog=false`, `fa=1`, `sw_d=0`):**
  - `Qwen2.5-0.5B`: `f16` span `329.8 / 316.5 / 302.9 / 278.7` (`pp=7,130 / 10,963 / 11,154 / 10,070`, `kv=12/27/51/99 MiB`) vs `q8_0` `313.4 / 283.9 / 262.2 / 221.3` (**`-20.6%` at 8K**, `kv=6.4/14.4/27.1/52.6 MiB`).
  - `Qwen3.5-0.8B`: `f16` span `168.2 / 164.7 / 161.1 / 154.8` (`pp=5,903 / 6,479 / 7,206 / 7,293`) vs `q8_0` `167.1 / 164.5 / 161.0 / 153.5` (**`-0.1%..-0.8%`**, `kv=6.6/14.6/27.4/52.9 MiB`).

## 7. Quality, Parity & Sanitizer Matrix

### 7.1 Teacher-Forced Quality & Routing Parity ([`quality_results.jsonl`](provenance/quality_results.jsonl), [`quality_phase4_rest.jsonl`](provenance/quality_phase4_rest.jsonl))

- **`Gemma-4-26B` (`4×256`, `32` TF pos, `262,144` vocab, raw markdown corpus `add_bos=1`):** `oracle_1579b02=278.953`, `z_rp0_f16=259.391 (cos=0.9712, kl=0.3098)`, `z_rp0_q8_mix=286.096 (cos=0.9370, rms=1.860, max=16.85, kl=0.5859, top1=0.625, top5_ov=3.5)` vs `z_rp0_q8_uni=302.297 (cos=0.9003, rms=2.187, max=18.78, kl=0.5390, top1=0.6875, top5_ov=3.3125)` (`q8_mix` improves PPL/cos/rms/max/top5_ov on `rp0`, while `q8_uni` has lower `kl_mean`, higher `top1`, and lower PPL on `rp1_ec`: `279.674` vs `288.126` — resolving `#83` with explicit trade-off), `z_rp1_ec_f16=279.312 (cos=0.9584)`, `z_rp1_ec_q8_mix=288.126 (cos=0.9436, min=0.7940, kl=0.5052)`, `z_rp1_ec_q8_uni=279.674 (cos=0.9367, min=0.6953, kl=0.4982)`. Routing (`g26_rp0_f16` vs `g26_rp1_q8_mix`, `480` records): **`topk_set_overlap_mean=0.978646`**, `exact_set_match_rate=0.860417`, `exact_ordered_match_rate=0.589583` *(note: row 8 of `quality_results.jsonl` records a `HDR_SIZE==128` assertion error from an earlier script version, so `0.978646` is not independently stored in `provenance/`)*. *(High absolute PPL ~`259–302` reflects raw markdown chunking on `-it` chat model without per-chunk chat templates.)*
- **`Qwen4-35B-A3B`:** `q4_hs_rp0` vs `q4_mono_rp0` **bit-exact** (`ppl=9.11138, 0.0 / cos=1.0 / kl=0.0`, `16` TF pos; `stab` `8` pos `5.67508` `0.0`). Guarded `#108`/`#111` `rp=1`: `q4_d_rp1_pr33386` aborted by swap watchdog (`40.4s, swap_d=2,516.8 MiB`), `q4_d_rp1_base` fail-closed skipped (`memory_pressure`, `repack_anon_mib=0`, `n_pos=1`, `0.0` vs `rp0`).
- **`OLMoE-1B-7B`:** `oracle=26.3829`, `o_off=26.2655 (cos=0.9991, top1=1.0)`, `o_lfu_ov=26.4660 (cos=0.9979, top1=1.0)`. Routing quirk: unaligned `0.3661` because `o_rt_off` emits `[(1,0),(2,1..15)]` while split-exec `o_rt_lfu_ov` omits prefill (`[(2,0..14)]`); aligned step `s+1 vs s` = `0.7385` (`0.966` steps `0–8` before greedy flip at gen tok 6).
- **`Gemma-4-E4B` (`ngl=24`, `n_pos=1`):** `StorageBacked` vs `RamResident` **bit-exact (`0.0`)**; both vs `1579b02` `cos=0.9981, kl=0.000131, top1=1.0, top5=5.0/5`.
- **`Qwen2.5-0.5B` CPU `rp=1`:** `oracle == base == pr33386` **bit-exact (`ppl=27.5987, 0.0`)** *(note: both Zwaan runs had `repack_anon_mib=0, repack_skipped_reason="no_candidates"`)*.

### 7.2 Honest Sanitizer Coverage Matrix (CUDA `13.5.79` locally vs release `12.8`)

| Check | Commit | Result | Coverage / Disclosure |
|---|---|---|---|
| `initcheck_qwen4_hs_rp0_lfu` | `b644977` -> `ece5f69` | `280` -> **`0 errors`** | Fixed uninitialized 224B gap in `io_d2h_pkt_` (`ec_active=1, ec_cap=34, hs=1`) |
| `memcheck` / `racecheck` `gemma_rp1_ec_q8_mix` | `b644977` | **`0 errors` / `0 hazards`** | `ec_active=1, ec_cap=467` (on `ece5f69`, `ec=0 host_pressure_critical` due to `swap0=2.9G`) |
| `initcheck_gemma_rp1_ec_q8_mix` | `b644977` | `0 errors` *(uncovered)* | **`ec_active=0, ec_cap=0 (host_pressure_critical)`** — `ec_active=1` path NOT covered |
| `racecheck_gemma_shrink_release_regrow` | `b644977` | **`0 hazards`** | Ran `--mode release_regrow` (`cap=16`), NOT full Z6.2 `cap=485->443` `shrink` racecheck |
| `memcheck` / `racecheck` `qwen4_hs_rp0_lfu`, `e4b_storage`, `olmoe_lfu_ov` | `b644977` | **`0` / `0`** | All clean |
| `initcheck_olmoe_lfu_ov` | `b644977` | `30,064 errors` | `100/100` printed frames verified inherited `1579b02` `Q2_K` kernel in `libggml-cuda.so` |
| `memcheck` / `racecheck` `gemma26_rp0_lfu_tp` (Z6.7 `poll=5`) | `51bf5ef4` | **`0` / `0`** | `ec_active=1, ec_cap=389 / 386` |
| `memcheck_qwen4_rp0_tp` (Z6.7 `poll=5`) | `51bf5ef4` | **`0 errors`** | Exercised `hybrid_split_active=0` (`rp=0` monolithic) |
| `EC_PROD_SRCS` ASan+UBSan+LSan / TSan | `ece5f69`, `51bf5ef4`, `df0fab84` | **PASS** | `test_zwaan_cpu_threadpool` `79/79` Release+ASan+UBSan+LSan on final `df0fab84` (`75/75` on `51bf5ef4`); TSan `test_zwaan_expert_cache` `0` warnings; Z6.7 TSan (`51bf5ef4`) `75/75` assertions pass with `79` warnings strictly from uninstrumented `libggml-cpu-icelake.so`/`libggml-base.so.1` hiding `ggml_barrier()` happens-before edges (no saved Z6.7 TSan log retained on disk) |

## 8. Achieved vs Aspirational, Failed Experiments & Community Credits

- **Achieved vs aspirational (`40 tok/s` Gemma / `500 tok/s` prefill):** On `4 GB` RTX 3050 Ti + `36.7 GB/s` DDR4, Gemma-4-26B reached **`33.34` span / `34.42` warm** (`rp=0`, Z6.7 `poll=5`, zero `libgomp`, zero swap) and **`35.23` span** (`repack_on_a2`, unmatched `ec_cap=460`) / **`35.01` span mean (`35.94` med) / `35.70` warm mean (`36.61` med)** (`rp=1`, `T2pr` `OMP=ON` in `z67_gemma_repeat.jsonl`). The `40 tok/s` / `500 tok/s` figures are **unmet Z6 stretch targets on this reference host — not mathematical impossibility** and **not** release gates; current hardware bottlenecks are PCIe H2D/D2H, CPU miss DDR4 bandwidth on 4-core Ice Lake, and 4 GB VRAM capacity for `ec_cap`.
- **Failed / reverted experiments (documented honestly):**
  1. **Aggressive A3 repack reclaim (`948a9c8`):** reverted (see §5.1).
  2. **`t=8` `poll=5` thread pool:** oversubscription cliff `7.48 t/s`, fixed via adaptive `poll=0` at `n >= logical_cores` (`19.20 t/s`).
  3. **`PR #34944` (Z6.2):** deferred (`+0` slots with `oo=0`).
  4. **Monitor stall incident (`#162–#165`):** ~`52 min` gap (`17:53` -> `18:45`) after `q4_d_rp1_pr33386` hung in swap thrash without `NotificationTimeoutSeconds` while `monitor` missed a tick (`@monitor resume` at `#165`). Prevented thereafter via mandatory `NotificationTimeoutSeconds: 420` on commands `>2 min` and per-arm guarded subshells.
- **Community credits:**
  - **`@nootxlm`** — Matched alternating benchmark protocol (`docs/benchmarks/nootxlm-matched-comparison-protocol.md`) that shaped every Z6 comparison.
  - **`@Alias4D`** — Independent Windows RTX 3050 Laptop `qwen35` reports (Discussion `#93`, `#63#discussioncomment-20735953`) surfacing CUDA 12.8 vs 13.5 UX, hybrid topology, and the `partial_gpu -> full_gpu` cliff tracked in Issue `#96` (PR `#99`).

## 9. Post-Z6 Backlog Ledger (`[backlog-note]`, Out of Z6 Scope)

- **`OLMoE` / MoE G3 native refusal:** `zwaan bench --share` (`native_inprocess`) refuses `hetero_moe` (`G3 dense native runtime`); wire MoE native execution into `bench_report/native.rs` in Z7.
- **`telemetry.rs` (`1192L`) split:** exceeds `<1000L` ceiling; split cleanly by domain (Linux/Windows/macOS/GPU).
- **Files `>800–900L` watchlist:** `candidates_tests.rs` (`954L`), `bench_report/sanitize.rs` (`906L`), `adaptive_cost.rs` (`905L`), `zwaan_moe_split_hybrid.cpp` (`900L`), `zwaan_qwen2_eval.cpp` (`873L`), `zwaan_qwen2_create.cpp` (`825L`), `hw_discovery/mod.rs` (`826L`), `bench_report/mod.rs` (`815L`), `native_plan.rs` (`812L`), `zwaan_admission.h` (`815L`).
- **`zwaan-core/src/engine/types.rs:301-302`:** `ContextParams::default()` hardcodes `4/8` instead of topology-resolved `default_cpu_threads()`.
- **`bench_report/mod.rs:354`:** checks `native_meta.get("backend")` while `native_meta` (`native.rs:455`) writes `"backend_name"`.
- **P3 cgroup v2 `effective_free_bytes()` edge case (`#205`):** distinguish `cg_free == 0` when `current >= limit` from "unknown" (`0`).
- **Thread pool / GGML future work (`#235`, `#243`, `#262`, `#267`):** dynamic SMT cap (`phys < n < logical`, e.g. `t=6`), flat/non-SMT `poll=0` vs `poll=5` validation, `workers[0]` affinity persistence after `clear_numa_thread_affinity()`, `cond_broadcast` while polling + `stop/pause/abort` cache line sharing, Windows >64 CPU / Group 0 affinity & macOS affinity no-op.
- **Unfinished sanitizer/coverage gaps:** `initcheck_gemma_rp1_ec_q8_mix` with `ec_active=1`, full `cap=485->443` `shrink` `racecheck`, `memcheck_qwen4` with `hybrid_split_active=1`, and CUDA `12.8` local parity if/when installed.
- **OLMoE routing dump alignment:** align split-executor prefill omission so `o_rt_off` and `o_rt_lfu_ov` share identical step indices.
- **CUDA ctx init delta (`-87.9 MiB`):** expose pre- vs post-CUDA-init VRAM headroom distinction between `zwaan plan` and `zwaan bench --share`.
- **Issue `#96` disposition:** remains OPEN awaiting user confirmation to close after `#99` + `#100`.

## 10. Explicit Z7 GO / NO-GO Decision

**Decision: `GO for Z7` (captured at Z6 closure `293fc970`; `v0.1.0-beta.5` release prep is tracked in this branch).**

All four frozen Z6 closure tracks (Z6.7 thread pool `#98`, safety floor telemetry + 5-condition repack matrix `#97`, Issue `#96` adaptive placement + `bench_report` unification `#99`, and consolidated evidence/provenance report `#100` merged at `293fc970`) are complete, verified across `5/5` green `main` CI checks (`7b25ce65`), ABI-clean (`47` symbols, zero `libllama`, zero `libgomp`, zero GGML patches), and backed by honest failure/limit disclosures.
