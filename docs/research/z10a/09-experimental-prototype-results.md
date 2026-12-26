# Z10-A.6 — Isolated Prototypes, Microbenchmarks & PLE Branch Evaluation

- **Base commit:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`wt-zwaan-z10a-prototypes` on `sprint/z10a-prototypes`, zero production edits)
- **Run date:** `2026-12-26T15:39Z–15:42Z` (serialized via `scratch/global-coordination/hw_lock.sh` for all compiles/CPU/GPU runs)
- **Host platform:** Intel Core `i5-11300H` (`4C/8T`, `p_core_ids=[0,1,2,3]`, `smt_siblings=[4,5,6,7]`, `L3=8 MiB`), NVIDIA GeForce RTX 3050 Ti Laptop (`3792.56 MiB` CUDA-visible, driver `620.85.02`, PCIe Gen3 x4), `31.12 GiB` DDR4.
- **Standalone prototype sources:** `scratch/wt-zwaan-z10a-prototypes/experiments/z10a/` (zero GGML patches, zero `libllama`, zero `libgomp`, zero `nvcc` required).
- **Epistemic labels:** `[MEASURED]` physical host run in this session · `[VERIFIED-DISK]` checksummed pre-existing Z7.0/Z6.0 artifact · `[MODELED]` analytical projection from verified BW constants · `[SYNTHETIC_TRACE]` clearly separated synthetic workload.

## Summary Verdict Matrix

| Workstream | Artifact / Branch | Primary Finding | Verdict |
|---|---|---|---|
| **PLE Re-Eval** | `sprint/z7.0-ple-experiment @ f2b3614` (`de24c4c`) | Cuts `-214.41..-429.66 MiB` D2H (`+3.67%..+4.65%` pp) on `partial_ngl21 oo=0`, minimal on `oo=1` (`-10..-20 MiB`), neutral on `full_ngl99` | **`CONDITIONAL GO`** (opt-in only; `NO-GO` default ON) |
| **P1 (`#33`)** | `p1_threadpool_affinity_bench.cpp` | Aligned gated barrier `-25.0%` p50 (`0.32->0.24 us`); P-core+`w[0]` pin `-32.4%` MoE p99 (`8.21->5.55 ms`); `poll=5` beats `poll=0` `41.7x` | **`CONDITIONAL GO`** |
| **P2 (`BENNY-9.3`)** | `p2_benny_expert_cache_sim.py` | Discovered **L0-L5 starvation** in `zwaan_expert_cache_lfu.cpp:160` (`L29=0.000` cold); 4-line fair-RR window lifts cold `+9.64 pp`, warm `+1.09 pp` (`-15.1%` H2D) | **`GO`** (`fair_rr` + warm-start + phase-sep; `NO-GO` LRU) |
| **P3 (`#29`)** | `p3_pcie_driver_probe.cpp` | Live `libcuda.so.1` probe: `144.33 ms` cold init; `4 MiB` pinned hits `99.7%` H2D / `100.2%` D2H; legacy `32 MiB 1T` DDR (`16.62 GB/s`) underestimates `4T/8T` (`38.57/39.40`) by `2.37x` | **`GO`** |
| **P4 (`#11`)** | `p4_prefix_attach_bench.cpp` | `attach_cached_prefix` `O(B^2*bs)` takes `187.904 ms` at `N=32768`; `O(B*bs)` streaming FNV / Merkle chain takes `0.240–0.273 ms` (**`687x–782x`**) | **`GO`** |
| **P5 (ABI/Link)** | Production engine untouched | Zero edits to `engine/` or `rust/`; `47` `T zwaan_*` ABI symbols, `ZERO_LIBLLAMA`, `ZERO_LIBGOMP` preserved by construction | **`PASS` (by construction)** |

---

## 1. PLE Branch Re-Evaluation (`sprint/z7.0-ple-experiment @ f2b3614`)

**Provenance & scope audit `[VERIFIED-DISK]`:**
- Original `experiment/gemma4-ple-contiguous @ 8290bd3` is **missing** (absent locally, on `origin`, in adjacent repos, patches, bundles, and agent caches). Commit `de24c4c` is a **fresh 6-line reconstruction** in `engine/src/zwaan_qwen2_graph.cpp:374-379` inserting `ggml_cont(ctx, inp_per_layer)` right after `ggml_permute(ctx, inp_per_layer, 0, 2, 1, 3)` when `ZWAAN_PLE_CONT=1` (default OFF), aligned with upstream `ggml-org/llama.cpp#31793` (`54fa06524ec8853ea2cc82958872346e0e01a293`).
- Re-verified directly against `scratch/z7-results/ple/` raw files:
  - `ab_runs_clean.jsonl` (`90` rows, `sha256: 55e3114eaa67c37f...`): **`15/15`** `(tag, n_ubatch)` pairs have identical `gen_tokens` across `cont=0/1`; `safety_floor_host_ok = 90/90` (`min host_avail_after_mib = 21857.2 MiB`), `safety_floor_vram_ok = 90/90` (`min vram_free_after_run_mib = 621.31 MiB`), `max swap_delta_mib = 0.371 MiB`, `max majflt = 0`.
  - `parity.json` (`91c0181a...`) & `oo0_parity.json` (`b5b46b62...`): **`11/11`** full-vocab (`262,144`) teacher-forced pairs report `max_abs=0.0`, `mean_abs=0.0`, `rmse=0.0`, `cosine=1.0`, `kl_base_cand=0.0`, `top1_match=true`, `nan=0`.
  - `nsys_summary.json` (`c8676a15...`) & `oo0_nsys_summary.json` (`6c2b104f...`): exact `nsys` memcpy attribution below.
  - `abi_ple.txt` (`da7113a5...`), `ldd_check.txt` (`aeab2240...`): `47` exact ABI symbols, `ZERO_LIBLLAMA=1`, `ZERO_LIBGOMP=1`.
- **Why tested scope is narrow & why opt-in remains mandatory (NEVER default-enable yet):**
  1. Only **`gemma-4-E4B-it-Q4_K_M.gguf`** (`n_layers=42`, `ple_dim=256`, RAM-resident `ple_storage_backed=0`) on one RTX 3050 Ti was measured; **Gemma-4-26B**, **Qwen4-35B-A3B (`ZWAAN_PLE_STORAGE=1`)**, Metal/Vulkan/ROCm, and multi-GPU are **`NOT_RUN`**.
  2. Under the **default** dense partial-split path (`partial_ngl21`, `op_offload=1`), `ggml_backend_sched` creates `297` splits and streams `~2.46 GiB` of CPU-resident weights H2D per prefill — only **1** `inp_per_layer` crossing occurs (`-10.21 MiB` at `ub=256`, `-20.46 MiB` at `ub=512`), producing negligible/overlapping gain (`+0.38%..+2.19%`).
  3. On `full_ngl99`, PCIe D2H delta is `0.00 MiB` (`-0.59%..+0.11%` throughput noise) while unconditionally paying `0.431 ms` `cpy_scalar` kernel overhead (though `ws_gpu` unexpectedly fell `-14.50 MiB` at `ub=512`).
  4. On `cpu_only`, unpinned CPU contention produced wild variance (`-39.82%` at `ub=32` to `+43.56%` at `ub=256`, trial `dec=2.96 tok/s`, `p99=1386 ms`); `ggml_cont` cannot be credited for `ub=256`.
  5. Default-enable should wait for **consumer-aware gating** (enable only when `arch.ple_dim > 0` AND actual cross-device CPU consumers exist after scheduler partitioning, accounting for `+2..+8 MiB` `ws_gpu` overhead) plus a `ZWAAN_PLE_STORAGE=1` repeat.

**`nsys` memcpy attribution (`pp=ub, gen=8`, `scratch/z7-results/ple/{nsys,oo0_nsys}_summary.json`):**

| Regime & `ub` | H2D MiB (`0->1`) | D2H MiB (`0->1`) | D2H ms (`0->1`) | D2H Delta | `cpy_scalar` + D2D (`cont=1`) | Clean Prefill `tok/s` (`0->1`) |
|---|---:|---:|---:|---:|---|---|
| `partial_ngl21 ub=256` (`oo=1`) | `2450.76 -> 2450.76` | `188.33 -> 178.12` | `60.26 -> 57.00` | `-10.21 MiB` (`-3.26 ms`) | `0.217 ms` + `43008 B (1.0 us)` | `440.82 -> 442.80` (`+0.45%`) |
| `partial_ngl21 ub=512` (`oo=1`) | `2464.51 -> 2464.51` | `288.83 -> 268.37` | `93.17 -> 86.01` | `-20.46 MiB` (`-7.16 ms`) | `0.431 ms` + `43008 B (1.0 us)` | `704.47 -> 719.91` (`+2.19%`, overlap) |
| `partial_ngl21_oo0 ub=256` (`oo=0`) | `1256.97 -> 1256.97` | `415.02 -> 200.61` | `137.50 -> 64.29` | **`-214.41 MiB` (`-73.22 ms`)** | `0.218 ms` + `43008 B (1.4 us)` | `109.08 -> 114.03` (**`+4.53%`**) |
| `partial_ngl21_oo0 ub=512` (`oo=0`) | `1285.22 -> 1285.22` | `743.02 -> 313.36` | `250.85 -> 100.76` | **`-429.66 MiB` (`-150.10 ms`)** | `0.434 ms` + `43008 B (1.3 us)` | `115.51 -> 119.75` (**`+3.67%`**) |
| `full_ngl99 ub=512` (`oo=1`) | `2872.72 -> 2872.72` | `0.00 -> 0.00` | `0.029 -> 0.028` | `0.00 MiB` | `0.431 ms` + `43008 B (1.1 us)` | `1982.64 -> 1981.04` (`-0.08%`) |

*(Note separate scheduler anomaly worth Z10-B audit: `partial_ngl21 oo=1` streams `2.46 GiB` H2D across `297` splits vs `1.29 GiB` / `21` splits on `oo=0`, yet `oo=1` prefills `6.1x` faster `704.5` vs `115.5 tok/s` because RTX 3050 Ti compute overwhelms 4C CPU even after PCIe streaming.)*

### PLE 12-Field Evaluation Card
- **Hypothesis:** Materializing permuted `inp_per_layer` via `ggml_cont` shrinks cross-device D2H copies from strided span (`10.46/20.96 MiB` at `ub=256/512`) to logical slice (`0.25/0.50 MiB`), reducing prefill TTFT and CPU workspace.
- **Baseline:** `ZWAAN_PLE_CONT=0` on the same binary built from `de24c4c` over unpatched GGML `1579b02` (`partial_ngl21` `oo=1`/`oo=0`, `full_ngl99`, `cpu_only`).
- **Controlled A/B:** Same binary, interleaved `cont=0/1`, `1` warmup + `3` clean trials (`90` rows), observers/timers/`nsys` OFF during timing, separate `nsys` runs.
- **Correctness:** `test_zwaan_c99_abi`, `test_zwaan_ple_storage` (incl. `O_DIRECT`), `test_zwaan_z4_architectures` GPU (`264 PASS, 0 FAIL`); `90/90` safety floors passed.
- **Numerical parity:** `11/11` full-vocab (`262,144`) logits bit-exact (`max_abs=0.0, kl=0.0, cosine=1.0, nan=0`); `15/15` greedy `gen_tokens` pairs identical (verified directly from `ab_runs_clean.jsonl`).
- **Speed:** `oo=0` prefill **`+3.67%..+4.65%`** (`ub=128/256/512`, non-overlapping trial ranges; `-157..-242 ms` TTFT), decode neutral (`-0.21%..+0.66%`). `oo=1` prefill `+0.38%..+2.19%` (overlapping at `ub=512`). `full_ngl99` neutral (`-0.59%..+0.11%`).
- **Memory:** `oo=0`: `ws_cpu` **`-31.01/-62.26/-117.76 MiB`** and `rss_anon` **`-28.4/-56.2/-115.7 MiB`** (`~55%` cut), `ws_gpu` **`+2/+4/+8 MiB`**. `full_ngl99 ub=512`: `ws_gpu -14.50 MiB`.
- **Complexity:** `6` lines in `zwaan_qwen2_graph.cpp:374-379` (no new ABI symbol, no GGML patch).
- **Hardware coverage:** Single host (`RTX 3050 Ti`, `gemma-4-E4B-it-Q4_K_M.gguf` only). `Gemma-4-26B`, `Qwen4`, `PLE_STORAGE=1`, Metal/Vulkan/ROCm **`NOT_RUN`**.
- **Regression risk:** Low while env-gated OFF; if enabled blindly without consumer detection, pays `+0.431 ms` `cpy_scalar` on `full_ngl99`, `+8 MiB` `ws_gpu` on tight VRAM, and potential CPU-only layout overhead (unverified due to noise).
- **Rollback plan:** Leave `ZWAAN_PLE_CONT` unset/`0` (default OFF); drop branch or revert `de24c4c` (`6` lines) with zero ABI impact.
- **Verdict:** **`CONDITIONAL GO`** — opt-in only for Z7.x/Z10-B follow-up with consumer-aware gating; **`NO-GO` for default ON / release merge**.

---

## 2. Prototype P1 — CPU Thread-Pool & Affinity Micro-Benchmark (`#33`)

- **Source:** `scratch/wt-zwaan-z10a-prototypes/experiments/z10a/p1_threadpool_affinity_bench.cpp`
- **Raw output:** `scratch/z10a-results/p1_threadpool_results.json` (`sha256: ba54bea105b230e0f28a661b41b3f1aca35323e1c3ce837f0fdfa72d507eb56a`)
- **Measured under:** `hw_lock.sh --swarm z10a prototyper p1_p4_cpu_bench 5` (queued behind `z8` verifier prio 3, ran cleanly once idle).
- **Topology auto-detected:** `physical=4` (`p_core_ids=[0,1,2,3]`), `logical=8` (`smt_siblings=[4,5,6,7]`, sibling pairs `(0,4),(1,5),(2,6),(3,7)`).
- **Workloads:** (1) Pure barrier ping-pong (`2000` iters; `500` for ephemeral spawn) isolating sync/wakeup latency & jitter; (2) Simulated MoE-30L token (`40` toks × `30` layers, `64×512` row dots over `8 MiB` shared weights).

### Measured Results (`[MEASURED]`, `PARITY_BIT_EXACT=1` across all 10 arms)

| Arm | `t` | `poll` | Bar `p50` (us) | Bar `p95` (us) | Bar `p99` (us) | Bar `max` (us) | `IQR/med` | MoE `p50` (ms) | MoE `p99` (ms) | `nvcsw/bar` | `nivcsw/bar` | CPU util% *(caveat)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ephemeral_spawn_4t` | 4 | 0 | `59.60` | `96.12` | `148.67` | `260.32` | `0.269` | `7.18` | `7.63` | `1.020` | `0.006` | `130.2%` |
| `unaligned_poll5_t4_unpinned` | 4 | 5 | `0.32` | `0.40` | `0.45` | `31.36` | `0.197` | `5.36` | `5.57` | `0.000` | `0.001` | `442.8%` |
| `aligned_gated_poll5_t4_unpin` | 4 | 5 | **`0.24`** | **`0.31`** | **`0.38`** | `6.03` | `0.160` | `5.64` | `8.21` | `0.000` | `0.000` | `560.1%` |
| `aligned_gated_poll0_t4_unpin` | 4 | 0 | `10.01` | `11.90` | `17.89` | `58.73` | `0.104` | `5.50` | `5.73` | `3.933` | `0.004` | `234.1%` |
| `aligned_gated_poll5_t4_pin` | 4 | 5 | `0.26` | `0.37` | `0.41` | **`3.46`** | `0.258` | **`5.20`** | **`5.55`** | `0.000` | `0.000` | `527.7%` |
| `aligned_gated_poll0_t4_pin` | 4 | 0 | `13.23` | `19.22` | `43.60` | `1046.12` | `0.388` | `5.67` | `6.57` | `3.705` | `0.001` | `207.4%` |
| `aligned_gated_poll5_t6_pin` | 6 | 5 | `0.30` | `0.40` | `0.45` | `21.77` | `0.228` | `3.64` | `4.19` | `0.000` | `0.000` | `100.1%*` |
| `aligned_gated_poll0_t6_pin` | 6 | 0 | `26.66` | `54.61` | `404.28` | `5650.69` | `0.287` | `5.65` | `35.74` | `8.404` | `0.030` | `174.4%` |
| `aligned_gated_poll5_t8_pin` | 8 | 5 | `0.36` | `0.47` | `0.51` | `38.32` | `0.220` | `3.49` | `8.03` | `0.000` | `0.001` | `857.8%*` |
| `aligned_gated_poll0_t8_pin` | 8 | 0 | `37.42` | `90.20` | `448.62` | `5465.00` | `0.219` | `5.09` | `7.30` | `12.322` | `0.026` | `202.6%` |

*(`*` **Measurement caveat:** For `poll=5`, total barrier wall time across `2000` iterations was `~0.48–0.72 ms`, smaller than Linux `1–4 ms` `getrusage(RUSAGE_SELF)` tick granularity — causing `t6`/`t8` CPU% quantization (`100.1%`, `857.8%`). Also, the `8 MiB` weight buffer fits in the `8 MiB` L3 cache, making `t6`/`t8` appear compute-faster (`3.64/3.49 ms`) than DDR-bandwidth-saturated real MoE inference where SMT siblings fight over `36.7–39.4 GB/s` DDR4 and GPU/OS IRQs caused the Z6.7 `t=8 poll=5` `3,201 ms` p99 cliff! Note even here `t8 poll=5` MoE `p99` jumped `2.3x` vs `p50` (`8.03` vs `3.49 ms`), whereas `t4_pin` stayed `1.07x` (`5.55` vs `5.20 ms`).)*

**Key takeaways:**
1. Persistent pool vs ephemeral spawn (`59.60 -> 0.24 us`, **`248x`** barrier win) confirms Z6.7 PR `#98`'s root cause.
2. **`alignas(64)` + gated `notify_all`** cuts barrier `p50` **`-25.0%`** (`0.32 -> 0.24 us`) and `p99` **`-15.6%`** (`0.45 -> 0.38 us`) over unaligned/unconditional broadcast (supports `#33` **Lane C upstream GGML PR**!).
3. **Pinning `workers[0]` + workers to distinct physical cores** (`t4_pin` vs `t4_unpin`) trims MoE `p50` `-7.8%` (`5.64 -> 5.20 ms`) and **`p99` `-32.4%` (`8.21 -> 5.55 ms`)** (`Lane A` outside GGML!).
4. **`poll=5` vs `poll=0`:** At `t=4`, `poll=0` inflates barrier `p50` **`41.7x`** (`0.24 -> 10.01 us`) and `nvcsw/bar` from `0.000 -> 3.933`. At `t=6/8` under zero external OS load, `poll=0` spikes `p99` to `404/449 us` (`nvcsw/bar = 8.4/12.3`), whereas on real loaded inference (`z67_t8_pp512_ab.jsonl`), `poll=5` at `t=8` starved OS/IRQ (`7.48 tok/s`, `p99=3,201 ms`). **Therefore:** keep `poll=5` on physical cores (`n <= phys`), keep adaptive `poll=0` for `n >= logical`, and test `phys < n < logical` (`t=6`) inside the real engine under DDR-saturated + GPU load before changing default.

### P1 12-Field Evaluation Card
- **Hypothesis:** Separating barrier atomics onto 64 B cache lines, gating `cond_broadcast` on `parked > 0`, and pinning `workers[0]` + workers to physical primaries cuts barrier latency, wakeup overhead, and MoE tail jitter vs unaligned/unpinned `poll=5` and `poll=0`.
- **Baseline:** `unaligned_poll5_t4_unpinned` (models shared-line barrier + unconditional `notify_all`), plus `ephemeral_spawn_4t` Z6.7 reference.
- **Controlled A/B:** Single binary, fixed `WorkData`, `64` barrier + `10` MoE warmups per arm, `2000` barriers + `40×30` MoE layers per arm, original affinity restored after each arm.
- **Correctness:** Compiles `-O3 -Wall -Wextra` (2 harmless warnings: `_GNU_SOURCE` redef, unused `pin_self_to_mask`); clean join/exit `0`.
- **Numerical parity:** **`PARITY_BIT_EXACT=1`** (`ref_sum = 1.22975397e+39`, exact IEEE-754 match across all `10` arms).
- **Speed:** Barrier `p50` `0.32 -> 0.24 us` (`-25.0%`), `p99` `0.45 -> 0.38 us` (`-15.6%`); MoE `p99` `8.21 -> 5.55 ms` (`-32.4%`) with P-core pin at `t=4`; `poll=5` beats `poll=0` `41.7x` on barrier latency at `t=4`.
- **Memory:** `+256 B` per thread pool barrier struct (`alignas(64)` across 5 atomics + mutex). Zero hot-path heap allocs.
- **Complexity:** Lane A `workers[0]` affinity (`~10` LOC in `zwaan_cpu_threadpool.h`/`zwaan_qwen2_eval.cpp`); Lane C `alignas(64)` + `parked` counter (`~15` LOC upstream PR to `ggml-cpu`).
- **Hardware coverage:** Measured on 4C/8T Ice Lake Linux only. Flat non-SMT, hybrid P/E Alder/Raptor Lake, AMD Zen X3D, Windows >64 CPU Group≥1, macOS QoS **`NOT_RUN`**.
- **Regression risk:** Low for `alignas(64)` + gated notify; **medium** if changing `poll` heuristically for `t=6` without real engine DDR+GPU testing (risk of OS/IRQ starvation).
- **Rollback plan:** `ZWAAN_CPU_TP_POLL` env override + `pin_decode_p_cores=false` revert immediately; Lane C change stays upstream until GGML rebase.
- **Verdict:** **`CONDITIONAL GO`** — proceed with Lane A `workers[0]` affinity persistence and Lane C upstream PR (`alignas(64)` + gated `notify_all`); defer changing `phys < n < logical` `poll` default pending real-engine DDR-bound A/B.

---

## 3. Prototype P2 — Benny Labs Expert-Cache Policy & Phase-Separated Simulator (`BENNY-9.3`)

- **Source:** `scratch/wt-zwaan-z10a-prototypes/experiments/z10a/p2_benny_expert_cache_sim.py`
- **Raw outputs:** `scratch/z10a-results/p2_benny_cache_sim.json` (`sha256: ed8d3184e0d4a4f2916cee6a63df20f6295d4ca2ea9be776c6d7bfe3d9cc791a`), `scratch/z10a-results/p2_benny_per_layer.csv` (`sha256: 2e58e7b3e756a8c00f7c0e3fa82394c24633ff27115c0362885dcaf04da04a0b`).
- **REAL `ARGETRC v1` traces extracted from `z0-z6-research-archive-2026-12-26.tar.zst` (`./profiles-and-benchmarks/z60-results/traces/`):**
  - `gemma26_train.bin` (`419ff819...`, `30L×128E, k=8`, `180` prefill + `17,100` decode recs) & `gemma26_eval.bin` (`46e7305e...`, **`0` prompt SHA-256 overlap** across `6+6` prompts, `576` decode tok, `expert_mib=3.1903`).
  - `olmoe_train.bin` (`c7d75b97...`, `16L×64E, k=8`, `96` prefill + `9,120` decode recs) & `olmoe_eval.bin` (`938ccabd...`, **`0` prompt SHA-256 overlap**, `576` decode tok, `expert_mib=2.1719` per `z60_replay_ext_olmoe.json`).
  - Verified hardware cost model (`06-roofline` & `z60_replay_ext_*`): `B_pcie=3.1169 GB/s`, `B_ddr_moe=18.2 GB/s`, `B_vram_eff=115.0 GB/s`. Breakeven reuse count for `Gemma-4-26B` (`3.1903 MiB`): **`M* = 6.9` hits** (`t_xfer=1.073 ms` vs `Δt_hit=0.155 ms/hit`).
  - Also verified Z6.0 archive replay baseline (`z60_replay_ext_gemma26_rp0.json`): even **clairvoyant Belady OPT** hits `0.7549` at `36.66 promos/tok` (`39.35 ms/tok` DMA ⇒ **`-3.78%` net regression** on Gen3 x4!).

> **Major Architectural Discovery — L0–L5 Promotion Starvation in `zwaan_expert_cache_lfu.cpp:160`:**
> `observe_layer_decode()` runs sequentially for `layer = 0..29` and returns early once `promos_this_step_ >= lfu_max_promos_per_tok` (`2`). On cold start (and during warm-start domain shifts), **early layers consume 100% of the promotion budget**, starving late layers (`L24–L29`) to **`0.0%–1.0%` hit rate**! Adding a 4-line rotating layer-window cursor (`fair_rr`: `start_l = (tok_step * max_promos) % n_layers`, window width `6`) fixes this completely — verified across **both real traces and synthetic domain shifts**!

### 3.1 Trace Distribution Diagnostics (Real Disjoint Eval Splits)

| Trace | `mean_gini` (min..max) | `mean_norm_entropy` | Reuse dist `p50 / p90 / p99` (tok) | Reuse `<50` tok |
|---|---:|---:|---:|---:|
| **`gemma26_eval`** (`REAL_ARGETRC_V1`) | `0.6315` (`0.5513..0.7594`) | `0.8497` | `2 / 17 / 138` | `96.01%` |
| **`olmoe_eval`** (`REAL_ARGETRC_V1`) | `0.4522` (`0.3437..0.5775`) | `0.9098` | `2 / 17 / 67` | `98.20%` |

### 3.2 Real `Gemma-4-26B` Disjoint Eval (`ec_cap=400`, `10.4%` of `3,840` experts)

| Policy | Prefill Hit | Decode OOD Hit | In-Domain Fit | `Promos` | `Evicts` | `re<50` | H2D (MiB) | Saved Compute (ms) | Net Serial DMA (ms) `[MODELED]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_pin` (train only) | `0.1104` | `0.3356` | `0.3918` | `0` | `0` | `0.000` | `0.0` | `7,102.9` | `+7,102.9` |
| `lru` (dynamic reactive) | `0.0729` | `0.4338` | `0.4503` | **`77,461`** | `77,061` | `0.893` | **`247,123.8`** | `9,180.7` | **`-73,955.7`** |
| `lfu_undecayed` | `0.0722` | `0.4423` | `0.3693` | `1,187` | `787` | `0.746` | `3,786.9` | `9,361.8` | `+8,087.8` |
| `decayed_lfu_zwaan_cold` | `0.0576` | `0.2763` | `0.2229` | `1,140` | `740` | `0.534` | `3,636.9` | `5,848.0` | `+4,624.5` |
| **`decayed_lfu_fair_rr`** *(fix)* | `0.0674` | **`0.3727`** (`+9.64 pp`) | `0.3038` | **`846`** | `446` | `0.639` | `2,699.0` | `7,888.9` | `+6,980.9` |
| `decayed_lfu_zwaan_warm` | `0.0931` | `0.4249` | `0.3915` | `907` | `907` | `0.566` | `2,893.6` | `8,992.1` | `+8,018.7` |
| **`decayed_lfu_zwaan_warm_fair`** | `0.0910` | **`0.4358`** (`+1.09 pp`) | `0.3788` | **`770`** | `770` | `0.587` | **`2,456.5`** | `9,223.9` | **`+8,397.5`** |
| `decayed_lfu_basalt` | `0.0618` | `0.2429` | `0.1822` | `1,140` | `740` | `0.359` | `3,636.9` | `5,141.1` | `+3,917.6` |
| `decayed_lfu_basalt_fair` | `0.0701` | `0.3679` (`+12.50 pp`) | `0.2997` | `1,138` | `738` | `0.621` | `3,630.6` | `7,787.1` | `+6,565.7` |
| `admission_margin` | `0.0576` | `0.2237` | `0.1989` | `562` | `162` | `0.432` | `1,793.0` | `4,735.3` | `+4,132.1` |
| `admission_margin_fair` | `0.0632` | `0.3096` (`+8.59 pp`) | `0.2648` | **`449`** | `49` | `0.633` | **`1,432.4`** | `6,553.0` | `+6,071.1` |
| `phase_separated` | `0.0944` | `0.4249` | `0.3911` | `908` | `908` | `0.567` | `2,896.8` | `8,992.9` | `+8,018.4` |
| **`phase_separated_fair`** | `0.0910` | **`0.4357`** | `0.3785` | **`768`** | `768` | `0.585` | **`2,450.2`** | `9,221.0` | **`+8,396.7`** |

**Per-layer starvation proof (`gemma26_eval`, `p2_benny_per_layer.csv`):**
- `decayed_lfu_zwaan_cold`: `L0–5 = 0.750` | `L12–17 = 0.152` | **`L24–29 = 0.010`** (`L0 = 0.838`, **`L29 = 0.000`**)
- `decayed_lfu_fair_rr`: `L0–5 = 0.531` | `L12–17 = 0.320` | **`L24–29 = 0.297`** (`L0 = 0.567`, **`L29 = 0.249`**)
- `decayed_lfu_zwaan_warm`: `L0–5 = 0.637` | `L12–17 = 0.352` | `L24–29 = 0.357` → `_fair`: `0.575 / 0.370 / 0.412` (`+5.5 pp` in late layers!)
- `decayed_lfu_basalt`: `L0–5 = 0.814` | `L12–17 = 0.002` | **`L24–29 = 0.000`** → `_fair`: `0.581 / 0.334 / 0.203`.

### 3.3 Real `OLMoE-1B-7B` (`ec_cap=256`, `25%` of `1,024` experts, `2.1719 MiB/exp`) & Capacity Sweep

- Key `ec_cap=256` results: `static_pin` `dec_ood=0.5306` (`net_ser=+4,077.8 ms`, `0` DMA) · `lru` `0.5349` (`33,931` promos, `73.7 GiB`, **`-20,681.2 ms`**) · `decayed_lfu_zwaan_cold` `0.4235` → **`fair_rr` `0.4728` (`+4.93 pp`, `-17.6%` promos)** · `decayed_lfu_zwaan_warm` `0.5460` → **`warm_fair` `0.5465` (`449` vs `532` promos, `-15.6%` H2D)** · `phase_separated` **`0.5472`** (`pre=0.1927`).
- **Low-capacity LRU thrash cliff (cap sweep):** `gemma26 ec_cap=128` (`< 8×30=240`) ⇒ **`lru = 0.0000`** (`136,799` promos) vs `zwaan_warm = 0.2050` (`439` promos); `olmoe ec_cap=64` (`< 8×16=128`) ⇒ **`lru = 0.0000`** (`72,960` promos) vs `zwaan_warm = 0.2448` (`146` promos). At `gemma26 ec_cap=520`: `zwaan_warm = 0.4896` (`1,025` promos) vs `static_pin = 0.4029`. At `olmoe ec_cap=512`: `zwaan_warm = 0.8001` (`636` promos) vs `lru = 0.8016` (`14,474` promos!).

### 3.4 `SYNTHETIC_TRACE` — Long-Horizon Domain Shift (`A → B → A` + Prefill Bursts, `30L×128E, cap=400`)

*(Explicitly labeled **`SYNTHETIC_TRACE`**, Zipf `alpha=1.1`, `500` tok Domain-A train, `1,500` tok eval with Domain-B shift `tok 400..999` + `3×16` uniform prefill bursts.)*
- `static_pin`: `in=0.5548` → **`shift=0.3443` (`-21.05 pp` OOD collapse!)**, `net_ser=+19,174.7 ms`.
- `lru`: `shift=0.3001` (`251,952` promos, **`-253,695.4 ms`**).
- `lfu_undecayed`: `shift=0.4272` (`1,298` promos, `+22,400.6 ms`).
- `decayed_lfu_zwaan_cold`: `shift=0.3590` (`in=0.1706`) → **`fair_rr`: `shift=0.4456` (`+8.66 pp`), `in=0.4499` (`+27.93 pp`!)**.
- `decayed_lfu_basalt`: `shift=0.1473` → **`_fair`: `shift=0.4428` (`+29.55 pp`!)** (still `2,937` promos vs `zwaan` `1,255`).
- `admission_margin`: `shift=0.3394` → **`_fair`: `shift=0.4448` (`+10.54 pp`)**.
- **`phase_separated` / `phase_separated_fair`:** **`0.4827 / 0.4794`** (`+13.84 pp` over `static_pin`, `1,236 / 1,147` promos, **`+25,558.9 / +25,470.6 ms`** net!).

### P2 12-Field Evaluation Card
- **Hypothesis:** Under PCIe Gen3 x4 (`M*≈6.9` hits breakeven), decayed LFU with hysteresis + phase separation outperforms static pinning under OOD shift and beats dynamic LRU by orders of magnitude on DMA cost; rotating layer admission eliminates early-layer starvation.
- **Baseline:** `static_pin` (ARGETRC train-only), `lru` (dynamic reactive), and current `decayed_lfu_zwaan_{cold,warm}` replica (`zwaan_expert_cache_lfu.cpp:129-283`).
- **Controlled A/B:** Matched `ec_cap` across all 13 policies on identical `REAL_ARGETRC_V1` disjoint splits (`overlap=0` verified via SHA-256) + labeled `SYNTHETIC_TRACE`.
- **Correctness:** `assert overlap == 0` enforced; `ARGETRC v1` 128B header / 140B record layout validated bit-exact against `zwaan_routing_trace.h:26-54`.
- **Numerical parity:** Policy simulator changes **placement only** — mathematically exact weight/logit parity (`max_abs=0.0` in engine, pending live Z10-B run).
- **Speed:** `fair_rr` lifts `gemma26` cold hit rate **`0.2763 -> 0.3727` (`+9.64 pp`)** and warm **`0.4249 -> 0.4358` (`+1.09 pp`, `-15.1%` H2D)**; `[MODELED]` net serial-DMA savings peak at **`+8,397.5 ms`** (`warm_fair`) vs `-73,955.7 ms` (`lru`). *(Real Z6.7 engine run still needed because `stream=15` DMA is mostly overlapped!)*
- **Memory:** `fair_rr` adds `0` bytes (1 integer cursor); lazy decay eliminates `O(L×E)` eager float scan on every `begin_decode_step` (adds 1 `uint32_t` step array = `15 KiB` for Gemma-4-26B).
- **Complexity:** `~4` LOC in `observe_layer_decode()` (`zwaan_expert_cache_lfu.cpp:160`); note `phase_separated` already holds implicitly during decode because `observe_layer_decode` isn't called in prefill — verify prefill doesn't mutate `lfu_scores_`.
- **Hardware coverage:** Trace-driven offline replay across `Gemma-4-26B` + `OLMoE` (`6+6` prompts each, `576` tok — **short trace caveat!**) + `SYNTHETIC_TRACE` (`1,500` tok). Live physical 4-way Benny Labs §9.3 sweep remains **`NOT_RUN`**.
- **Regression risk:** Low for `fair_rr`; minor risk that rotating window delays urgent layer-0 promotion by up to `~5` tokens on extreme single-layer bursts (mitigated by window width `6` and warm-start).
- **Rollback plan:** Single config flag `lfu_fair_layer_rr=false` reverts to exact sequential behavior.
- **Verdict:** **`GO`** — prioritize `fair_rr` layer-rotation + lazy decay into Z10-B live `ExpertCache` A/B; **`NO-GO`** for dynamic LRU (and Gen3 x4 Belady-style high-churn promotion) and naive unrotated `admission_margin`.

---

## 4. Prototype P3 — Active Runtime PCIe H2D/D2H + DDR Micro-Probe (`#29`)

- **Source:** `scratch/wt-zwaan-z10a-prototypes/experiments/z10a/p3_pcie_driver_probe.cpp` (pure C++17 + `dlopen("libcuda.so.1")`, **zero `nvcc`**, zero `libllama`/`libgomp`).
- **Raw output:** `scratch/z10a-results/p3_pcie_results.json` (`sha256: 553149279e141fa5a7af24937f95658f1d4c8b4dc7c6aebab1106811b48e3fef`).
- **Measured under:** `hw_lock.sh --swarm z10a prototyper p3_pcie_probe 6 ... --gpu-idle-gate` (queued `~19s` behind `z8` tokenizer, then passed `--gpu-idle-gate` with `3695.3 / 3792.6 MiB` free VRAM on physical **NVIDIA GeForce RTX 3050 Ti Laptop GPU**!).
- **Delta vs existing `zwaan_adaptive_exec.h:206-267`:** Production C++ currently probes **only** pinned H2D `16 MiB` (no D2H, no pageable, no small-packet latency, no Rust bridge) + fixed **`32 MiB 1T`** DDR read.

### Measured Cold Startup Cost (`[MEASURED]`, Total = `144.33 ms`)
`dlopen("libcuda.so.1")`: `1.18 ms` · `cuInit(0)`: `64.30 ms` · `cuCtxCreate_v2`: `77.66 ms` · `first cuMemAlloc(1M)`: `0.11 ms` · `first cuMemAllocHost(1M)`: `0.73 ms` · `first H2D(1M)`: `0.36 ms`. *(Note: inside an already-initialized engine context, `cuInit+cuCtxCreate` = `141.96 ms` is **already paid**!)*

### Measured PCIe Gen3 x4 Matrix (`[MEASURED]`, 1 warmup + 7–9 samples, `roundtrip_parity_16m=true`)

| Size | Pinned H2D `GB/s` (`relIQR`) | Pinned D2H `GB/s` (`relIQR`) | Pageable H2D `GB/s` | Pageable D2H `GB/s` | Pinned H2D `wall / ev` us | Pageable D2H `wall / ev` us |
|---:|---:|---:|---:|---:|---:|---:|
| `4 KiB` | `0.305` (`0.024`) | `0.349` (`0.033`) | `0.366` | **`0.233`** | `13.44 / 6.59` | `17.60 / 11.01` (`1.50x` slower) |
| `64 KiB` | `1.991` (`0.027`) | `2.163` (`0.009`) | `1.758` | **`1.123`** | `32.91 / 26.05` | `58.35 / 51.55` (`1.93x` slower) |
| `1 MiB` | `3.030` (`0.002`) | `3.179` (`0.007`) | `2.665` | **`1.434`** | `346.10 / 339.30` | `731.42 / 724.13` (`2.22x` slower) |
| **`4 MiB`** | **`3.108`** (`0.004`) | **`3.261`** (`0.003`) | `2.979` | `2.318` | `1349.6 / 1341.8` | `1809.2 / 1802.5` (`1.41x` slower) |
| `16 MiB` | `3.102` (`0.004`) | `3.249` (`0.006`) | `3.068` | `2.514` | `5407.7 / 5400.5` | `6674.7 / 6667.3` (`1.29x` slower) |
| `64 MiB` | `3.116` (`0.004`) | `3.255` (`0.011`) | `3.102` | `2.739` | `21539.1 / 21529.6` | `24500.6 / 24489.5` (`1.19x` slower) |

### Measured DDR Read Probe Delta (`zwaan_adaptive_exec.h:246` Legacy vs `16×L3 = 128 MiB` MT)
- Legacy `32 MiB 1T`: **`16.62 GB/s`** (**underestimates sustained DDR BW by `2.37x`!**)
- `128 MiB 1T`: `17.89 GB/s` · `128 MiB 4T`: **`38.57 GB/s`** · `128 MiB 8T`: **`39.40 GB/s`**

*(Key design finding: `4 MiB` pinned captures **`99.7%`** of `64 MiB` H2D and **`100.2%`** of D2H in only `~1.3 ms/sample` vs `5.4 ms/sample` at `16 MiB` — so probing **all four** arms (`pinned H2D/D2H` + `pageable H2D/D2H`) at `4 MiB` + `4 KiB` latency fits in **`< 40 ms`** total inside an existing CUDA context!)*

### P3 12-Field Evaluation Card
- **Hypothesis:** A `4 MiB` multi-arm (`pinned`/`pageable` × `H2D`/`D2H` + `4 KiB` latency) CUDA Driver probe plus L3-exceeding MT DDR sweep accurately captures asymmetric link ceilings (`pageable D2H` penalty, `MT DDR`) in `<50 ms` warm (no `16 MiB` excess).
- **Baseline:** `zwaan_adaptive_exec.h:206-267` (`16 MiB` pinned H2D-only + fixed `32 MiB 1T` DDR `16.62 GB/s`; Rust `gpu.rs:162-169` theoretical `3.2 GB/s` est).
- **Controlled A/B:** Same probe process, identical GPU/buffers, `1` warmup + `7–9` samples, `relIQR <= 0.049` across all `24` cells.
- **Correctness:** `cuInit`/symbol checks fail closed; `16 MiB` H2D → D2H `memcmp == 0` verified; clean CUDA context/stream/event/host teardown.
- **Numerical parity:** **`roundtrip_parity_16m = true`** (byte-exact `0xA5` page-varied pattern).
- **Speed:** Probe budget shrinks from `~30+ ms` (H2D `16 MiB` alone) to **`~35–40 ms` warm for ALL 4 transfer arms + `4 KiB` latency**; cold standalone `dlopen+cuInit+cuCtxCreate` = `144.33 ms`.
- **Memory:** Peak `4 MiB` VRAM + `4 MiB` pinned + `4 MiB` pageable during production probe (`64 MiB` only in this sweep).
- **Complexity:** `~80` LOC extending `zwaan_adaptive_exec.h` (Lane A, zero ABI symbols); optional `zwaan-probe` helper or `--probe-pcie` opt-in for Rust planner.
- **Hardware coverage:** Measured on RTX 3050 Ti Gen3 x4 + 4C/8T DDR4. Gen4/5 x16, Optimus D3cold (`#20` must skip wake unless `--allow-wake`), UMA (`skip, xfer=0`), ROCm/HIP, Vulkan, Metal **`NOT_RUN`**.
- **Regression risk:** Low — bounded `<50 ms` warm budget, skip on UMA and D3cold-suspended dGPU, fall back to theoretical estimate if `rel_iqr > 0.35` or driver call fails.
- **Rollback plan:** Env opt-out / revert to `estimate_pcie_bw_gbs()` theoretical constant (`pcie_bw_measured=false`).
- **Verdict:** **`GO`** — adopt `4 MiB` pinned+pageable H2D/D2H + `4 KiB` latency + `16×L3` MT DDR in Lane A `#29`, guarded by UMA & D3cold skips.

---

## 5. Prototype P4 — `attach_cached_prefix` `O(B^2 × bs)` vs `O(B × bs)` (`#11`)

- **Source:** `scratch/wt-zwaan-z10a-prototypes/experiments/z10a/p4_prefix_attach_bench.cpp` (exact replica of `engine/src/zwaan_paged_kv_share.cpp:21-37,58-82,475-540 @ 6c909ff7`).
- **Raw output:** `scratch/z10a-results/p4_prefix_results.json` (`sha256: 10dd48d3d15d4bb3ed13e8b8fd24378be9e88c14f2f680dc6fb8865a98cd07cd`).
- **Measured under:** `hw_lock.sh --swarm z10a prototyper p1_p4_cpu_bench 5` (same idle slot right after P1).
- **Root cause verified:** On every block `lb = 0..B-1`, `attach_cached_prefix` allocates a fresh `PrefixIdentity`, copies `tokens[0 .. b_start+n_valid]` (`zwaan_paged_kv_share.cpp:496`), re-hashes the entire prefix from byte 0 (`:498`), and runs full `operator==` over `token_ids` (`:511`) — **while holding `PagedKvCache::mu_`!**
- **Subtle exact-hash finding:** Line `74` mixes `pos_start` *before* `token_ids` (`:77`). Moving `pos_start` *after* `token_ids` (1-line change in `hash_prefix_locked`) enables a **bit-exact running FNV-1a state** (`stream_fnv_exact`); alternatively, `chained_hash` chains `(prev_hash, b_start, n_valid, block_tokens)` + `prev_block_id` parent check (true Merkle chain, `O(bs)` per block, `O(1)` parent equality).

### Measured Scaling Results (`[MEASURED]`, `bs=16`, `reps=7` for `B<=256` / `3` for `B>=1024`)

| `B` (blocks) | `N` (tokens) | Baseline `O(B^2·bs)` ms | Tokens Copied/Hashed | `stream_fnv` `O(B·bs)` ms | Speedup (`stream`) | `chained` `O(B·bs)` ms | Speedup (`chained`) | Parity & Mutation Reject |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `16` | `256` | `0.0172` | `2,176` | `0.0016` | **`10.7x`** | `0.0016` | **`10.8x`** | `eq=1, mut_rej=1` |
| `64` | `1,024` | `0.2001` | `33,280` | `0.0062` | **`32.4x`** | `0.0064` | **`31.4x`** | `eq=1, mut_rej=1` |
| `256` | `4,096` | `3.0268` | `526,336` | `0.0261` | **`116.1x`** | `0.0276` | **`109.5x`** | `eq=1, mut_rej=1` |
| `1,024` | `16,384` | `47.5871` | `8,396,800` | `0.1062` | **`448.2x`** | `0.1122` | **`424.2x`** | `eq=1, mut_rej=1` |
| **`2,048`** | **`32,768`** | **`187.9040`** | **`33,570,816`** | **`0.2734`** | **`687.3x`** | **`0.2402`** | **`782.3x`** | `eq=1, mut_rej=1` |

*(Confirmed quadratic `4x` token / `~4x` wall-time growth per doubling of `B`: `3.03 -> 47.59 -> 187.90 ms`, **actually exceeding** `algo-auditor`'s `50–150 ms` estimate at `32K`! At `64K` (`B=4096`), extrapolated baseline stalls `mu_` for `~750 ms` per admission vs `~0.5 ms` chained! Note `rust/crates/zwaan-cli/src/bench_report/serving_ext.rs` is pure schema serialization — validation nits tracked in `z77-fix`, not a compute bottleneck.)*

### P4 12-Field Evaluation Card
- **Hypothesis:** Replacing per-block full-prefix copy + re-hash in `attach_cached_prefix` with incremental chained block hashing + `prev_block_id` eliminates `O(B^2·bs)` admission stalls while preserving exact prefix-identity collision safety.
- **Baseline:** Exact replica of `zwaan_paged_kv_share.cpp:21-37,58-82,475-540 @ 6c909ff7` (`O(B^2·bs)` copy + FNV-1a + `operator==`).
- **Controlled A/B:** Same binary, identical 12-field metadata + deterministic pseudo-random token streams across `B ∈ {16,64,256,1024,2048}` (`N=256..32768`), median of `3–7` reps.
- **Correctness:** Single-token mid-prefix mutation (`tokens[N/2] ^= 1`) accurately stopped matching at exact block `B/2` (`mut_rej=1` on all 5 sizes).
- **Numerical parity:** `stream_fnv` matched independent full-prefix hashes **bit-for-bit** (`eq=1`, `pos_start` after `token_ids`); `chained` matched exact hit lengths (`matched == base_matched`, `eq=1`). Zero logit impact.
- **Speed:** **`10.8x`** (`N=256`) → **`116.1x`** (`N=4K`) → **`448.2x`** (`N=16K`) → **`782.3x`** (`N=32K`, `187.904 -> 0.240 ms`).
- **Memory:** Eliminates `O(B)` heap reallocations and transient `O(N)` `query.token_ids` copies per block; `sealed_prefix` entries shrink from `O(B^2·bs)` stored prefix tokens (if kept per block!) to `O(B·bs)` per-block tokens + `uint32_t prev_block_id`.
- **Complexity:** `~30–40` LOC inside `zwaan_paged_kv_share.cpp` (`hash_prefix_locked`, `make_block_prefix_id_locked`, `attach_cached_prefix`, plus storing `prev_block_id` & `prev_block_gen` on `BlockEntry` and checking `compat_digest`!). Note `hash_prefix_locked` only lives in RAM (no on-disk format persisted).
- **Hardware coverage:** Pure portable C++17 CPU; applies identically on Linux, Windows, macOS, CUDA, Metal, Vulkan, ROCm.
- **Regression risk:** Low — ensure `prev_block_gen` generation guard protects against ABA block reuse, and remember to keep `isolation_domain` + `compat_digest` in the initial `meta_base` hash (`01b` flagged `matches_non_domain` omission separately!).
- **Rollback plan:** Revert single `zwaan_paged_kv_share.cpp` commit (zero ABI change, zero persistent cache schema).
- **Verdict:** **`GO`** — high-impact, low-risk Lane A fix; prerequisite before `#39` 32K–64K prefix-reuse benchmarking.

---

## 6. P5 — Production ABI & Link Hygiene Check

Production `engine/` and `rust/` trees in `wt-zwaan-z10a-prototypes` were **not modified** (all prototypes are standalone files under `experiments/z10a/` compiling into `scratch/z10a-builds/cmake/`). Therefore, **`47` `T zwaan_*` C ABI symbols**, **`ZERO_LIBLLAMA`**, and **`ZERO_LIBGOMP`** are **preserved by construction**.

## 7. Artifact Manifest & SHA-256 Checksums

| File | SHA-256 | Role |
|---|---|---|
| `scratch/z10a-results/p1_threadpool_results.json` | `ba54bea105b230e0f28a661b41b3f1aca35323e1c3ce837f0fdfa72d507eb56a` | P1 raw timings + parity |
| `scratch/z10a-results/p2_benny_cache_sim.json` | `ed8d3184e0d4a4f2916cee6a63df20f6295d4ca2ea9be776c6d7bfe3d9cc791a` | P2 policy matrix + cap sweep |
| `scratch/z10a-results/p2_benny_per_layer.csv` | `2e58e7b3e756a8c00f7c0e3fa82394c24633ff27115c0362885dcaf04da04a0b` | P2 per-layer starvation proof |
| `scratch/z10a-results/p3_pcie_results.json` | `553149279e141fa5a7af24937f95658f1d4c8b4dc7c6aebab1106811b48e3fef` | P3 live RTX 3050 Ti PCIe+DDR |
| `scratch/z10a-results/p4_prefix_results.json` | `10dd48d3d15d4bb3ed13e8b8fd24378be9e88c14f2f680dc6fb8865a98cd07cd` | P4 `O(B^2)` vs `O(B)` scaling |
| `scratch/z10a-results/traces/traces/gemma26_train.bin` | `419ff8197924eb3bf47f745c078ed95e02a50f1190290ae04d5c6ff1b508a86e` | Real `ARGETRC v1` train trace |
| `scratch/z10a-results/traces/traces/gemma26_eval.bin` | `46e7305e9b528a734e6f87c941f27ecd2dad12893736e4b5b4dafdc5ce29885e` | Real `ARGETRC v1` eval trace |
| `scratch/z10a-results/traces/traces/olmoe_train.bin` | `c7d75b972fb3fa6cb767d11c6b30fdc1f8b62d2a1e7990b8f668b03121ef9014` | Real `ARGETRC v1` train trace |
| `scratch/z10a-results/traces/traces/olmoe_eval.bin` | `938ccabd9af123e79afd743e420faccd09b8fdea589f4b5836b291c01d061f73` | Real `ARGETRC v1` eval trace |
| `scratch/z7-results/ple/ab_runs_clean.jsonl` | `55e3114eaa67c37fa9315fe3e0d4c4fd3ef44e4f81a837c3d95526851c8e11f4` | Z7.0 PLE 90-row clean A/B |
| `scratch/z7-results/ple/nsys_summary.json` | `c8676a15a4545469b0b0edb1df11b3e1d7549cd62286839826c4f13984afbd3c` | Z7.0 `oo=1` nsys summary |
| `scratch/z7-results/ple/oo0_nsys_summary.json` | `6c2b104facc0bd66e6cd916ea95987cb9c1b9fc07d0a197ff0cc2aa875b3cda2` | Z7.0 `oo=0` nsys summary |
| `scratch/z7-results/ple/parity.json` | `91c0181ab4033bb69006a54cf3601949c9edd8e5c6e1144ca32d6093e70dafc6` | Z7.0 9-pair logits parity |
| `scratch/z7-results/ple/oo0_parity.json` | `b5b46b624ad0479469d5c4c9797f7acd605f31371648248fa7de6990d9bb2a4a` | Z7.0 2-pair `oo=0` parity |
