# Z10-A.5 — Roofline, Critical-Path Bottleneck & Benny Labs Analysis

- **Base commit audited:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`wt-zwaan-z10a-research`)
- **Primary provenance:** `docs/measurements/z6-final-report/REPORT.md` + `provenance/*.jsonl`, `docs/measurements/z7-final-report/REPORT.md`, `docs/measurements/g3p-perf-sprint/{G3P_FINAL_REPORT.md,p9_hardware_roofline.json}`, `docs/benchmarks/nootxlm-matched-comparison-protocol.md`, `docs/plans/z7-architecture-contracts.md §9.3`, `~/agent-memory/projects/mamba-fix/{v08_bandwidth_census.md,cuda_small_copy_costs_3050ti.md,zwaan-z62-expert-residency-checkpoint.md}`.
- **Math discipline:** Zero linear addition of independent speedup percentages. Zero double-counting of overlapped CPU/GPU/DMA intervals. Every speedup calculation uses exact Amdahl `S = 1 / ((1 - f) + f / k)` or explicit non-overlapped critical-path sums.
- **Epistemic labels:** `[VERIFIED]` measured on physical hardware · `[INFERRED]` algebraically derived from verified logs · `[ESTIMATED]` analytical/theoretical spec · `[ASPIRATIONAL]` stretch target, **NOT** guaranteed · `[NOT_RUN]` unexecuted.

---

## 1. Physical Reference Platform & Measured Ceilings

| Subsystem | Hardware / Spec | Theoretical Ceiling `[ESTIMATED]` | Measured Sustained Ceiling `[VERIFIED]` | Source / Caveat |
|---|---|---|---|---|
| **CPU** | Intel Core `i5-11300H` (4C/8T, Ice Lake, AVX-512 VNNI/VBMI, `libggml-cpu-icelake.so`) | Dual-ch DDR4-3200 = `51.2 GB/s` | **Z5/Z6 `hw_discovery/bandwidth.rs`:** `17.62–20.01 GB/s` (1T) → `36.05 GB/s` (4T) → **`36.14–36.71 GB/s`** (8T) · **v08 census (2026-09-26):** **`42.2 GB/s`** (4T, 8T no better) | Difference (`36.7` vs `42.2 GB/s`) reflects probe kernel (scalar Rust `stream_sum_u64` vs census SIMD read loop) & OS load; `bandwidth.rs` value calibrates planner (`adaptive.rs:37`) |
| **GPU VRAM** | NVIDIA RTX 3050 Ti Laptop (SM 8.6, 20 SMs, 2048 KiB L2, `4096 MiB` nominal / `3792.56 MiB` CUDA-visible) | 128-bit GDDR6 @ 6001 MHz × 2 = **`192.03 GB/s`** | **`187.27 GB/s`** read (`97.5%`), `180.11` copy, `180.27` triad (`p9_hardware_roofline.json`); `184 GB/s` f16 attn (`v08_bandwidth_census.md`) | Local CUDA `13.5.79` (driver `620.85.02`); CI releases CUDA `12.8` (`[NOT_RUN]` locally) |
| **PCIe Link** | dGPU wired **Gen3 x4** (endpoint x16 clamped to root port x4, `gpu.rs:193-218`) | Raw `8 GT/s × 4 × 128/130 / 8` = **`3.938 GB/s`** (`×0.82` planner est = `3.2 GB/s`) | **`3.14 GB/s`** H2D pinned (`v08_bandwidth_census.md`); `608 KiB` D2H: `217.71 µs` pinned (`2.86 GB/s`) vs `264.47 µs` pageable (`2.35 GB/s`) (`p9_hardware_roofline.json`) | 4 KiB page round-trip dominates small copies: `7.37 µs` pageable / `8.17 µs` pinned H2D (`cuda-small-copy-costs-3050ti.md`) |
| **Storage** | SATA SSD (`btrfs zstd:3`) | **`~500–550 MB/s`** seq read (`0.50 GB/s` planner default, `adaptive.rs:28`) | Cold reads hit swap/page-cache pressure (`10.7–59.6 GiB` read on `repack_on_a2`); warm `c4096_p512` `Qwen4` read only `4.89 MiB` (`REPORT.md:88,94`) | Linux `7.3.9-zen1-1-zen`, `vm.swappiness=100`, MGLRU `0x0007`, `4 GiB zram0` + `512 MiB` swapfile |
| **Host RAM** | `31.12 GiB` (`31,868.7 MiB`) DDR4 | `51.2 GB/s` | Effective safety floor `1,912.1 MiB` (`6%` total, `safety_floor.rs`) | `swap_free_floor_bytes = 576.0 MiB` (`4.5 GiB / 8`) |

> **Key ratio (the physics of this host):** VRAM (`187.3 GB/s`) is **`5.1×`** faster than Z5-measured DDR4 (`36.7 GB/s`) and **`59.6×`** faster than PCIe Gen3 x4 H2D (`3.14 GB/s`), and **`375×`** faster than SATA SSD (`0.50 GB/s`). On MoE models exceeding `3.79 GiB`, **moving experts per token across PCIe is ~12× slower than computing them in-place on CPU DDR4** (`36.7` vs `3.14 GB/s`, or `~18.2` effective MoE DDR vs `3.14` PCIe = **`5.8×`**!).

---

## 2. Measured Baselines & Stretch-Target Gap (`[VERIFIED]` vs `[ASPIRATIONAL]`)

### 2.1 Reference Model Baselines (RTX 3050 Ti Laptop, `-DGGML_OPENMP=OFF`, Zero `libgomp`)

| Model | Config / Mode | Decode Span (tok/s) | Decode ms/tok | Warm Decode (tok/s) | Prefill (tok/s) | Prefill ms/tok | Reference vs `llama.cpp 1579b02` |
|---|---|---:|---:|---:|---:|---:|---|
| **`Gemma-4-26B Q4_0`** (13.45 GiB MoE, `262K` vocab) | **Z6.7 `poll=5`, `rp=0`, `ec=lfu`, `ec_cap=400`, `hit=0.4085`** (`3` clean) | **`32.97–33.34` (mean `33.11`)** | **`29.99–30.33` (mean `30.20`)** | **`33.93–34.42` (mean `34.15`)** | `44.6–45.9` (`PP45`); `44.2` (`PP512` `t=4/8`) | `21.79–22.62` | `+33.2%` vs Z6.7 `T0` (`24.855`), `+6.1%` vs GCC `libgomp` `T2pr` (`31.200`) |
| `Gemma-4-26B Q4_0` | Z6.6 `nootxlm` 6-sess (`ctx=2048, f16, tp=NULL`) | `23.756` (med) | `42.10` | `23.286` | `46.57` (`P2`) | `21.47` | **`+24.5%`** vs `llama.cpp` `19.081` (Z6.6 A2: `26.249` vs `19.955`, `+31.5%`) |
| `Gemma-4-26B Q4_0` | Z6.7 `rp=1`, `T2pr` (`libgomp`, **unmatched `ec=460`**, `swap_d=2.2 GiB`) | `35.01` (med `35.94`) | `28.56` | `35.70` (med `36.61`) | `62.9` | `15.90` | Unmatched vs `rp=0 ec=400`; `repack_on_a2` aborts under `cold_fadvise` |
| `Gemma-4-26B Q4_0` | Z6.6 sweep `c32768/p4096` (`q8_0, ec=252, rp=1`) | `21.20` (`all 19.85`) | `47.17` | — | **`70.6`** | **`14.16`** | `llama.cpp` OOM'd at `8K` (`REPORT.md:72-76`) |
| **`Qwen4-35B-A3B Q4_K_M`** (30.64 GiB hybrid GDN+QSA+PLE) | Z6.5/6 `hs=1, rp=0, ec=158` (`c2048/p64`) / Z6.7 warm (`ec=0, hs=0`) | `15.13` (`all`) / `16.10` (warm) | `66.09 / 62.11` | — | `43.03` / **`133.87`** (`c4096/p512` warm) | `23.24` / **`7.47`** | `28.5×–30.4×` vs Z5 (`0.53`); `-1.89 GiB` RSS vs `llama.cpp` `16.25` |
| **`OLMoE-1B-7B Q2_K`** (2.39 GiB MoE, fits VRAM) | GPU `nootxlm` 6-sess / sweep `p512` | **`205.515`** | **`4.87`** | `203.274` | `564.58` / **`2,265–2,305`** | `1.77` / **`0.43–0.44`** | `llama.cpp` `204.103` span / `841.66` pp |
| `OLMoE-1B-7B Q2_K` | `moe-cpu` (`c512/p64`: `ec=off` vs `ec=1024`) | `50.08` → `195.12` span (`184.80` all); Z6.7 `ec=0` `63.79/64.57` | `19.97` → `5.13` | — | `115.7` (`ec=0 TP`) | `8.64` | **`3.69×`** from ExpertCache (`100%` hit in VRAM) |
| **`Qwen2.5-0.5B Q4_0`** (dense, G3-P C1 / Z6.7) | Full GPU (`ngl=99, f16 KV`) | `332.2–334.55` | `2.99–3.01` | — | `7,111–13,954` | `0.07–0.14` | `+11.2%` vs vanilla `1579b02` (`298.8`); `zwaand c=4`: `478.90 tok/s` agg |
| **`Qwen3.5-0.8B Q4_0`** (dense hybrid) | Full GPU (`ngl=25, f16 KV`) | `167.48–169.37` | `5.90–5.97` | — | `5,700.8–8,127.9` | `0.12–0.18` | `q8_0` KV `-45.8%` VRAM, `-0.1..-0.8%` decode at 8K |
| **`Gemma-4-E4B Q4_K_M`** (dense+PLE) | Partial GPU (`ngl=21..36/42`) | `13.99–14.20` (`Storage` vs `Ram`); Z6.7 `ngl` GPU `49.98` | `20.01–71.5` | — | `142.1–763.2` | `1.31–7.04` | `ZWAAN_PLE_CONT=1` saves `214–430 MiB` D2H (`z7-final-report/REPORT.md:236`) |

### 2.2 Stretch-Target Gap Budget (`[ASPIRATIONAL — NOT GUARANTEED]`)

| Target (`post-alpha-backlog.md:30`) | Target Budget | Current Z6.7 `Gemma-4-26B` (`rp=0, ec=400`) | Absolute Gap | Relative Reduction / Speedup Needed | Feasibility Assessment |
|---|---:|---:|---:|---:|---|
| **Decode `40+ tok/s`** | **`25.00 ms/tok`** | Span mean `30.20 ms/tok` (`29.99–30.33`) · Warm mean `29.29 ms/tok` (`29.05–29.47`) | **`5.20 ms/tok`** (span mean; `4.99–5.33`) · **`4.29 ms/tok`** (warm mean; `4.05–4.47`) | **`-17.23%`** (`1.208×`) span · **`-14.63%`** (`1.171×`) warm | **Plausible stretch** *only* if `cpu_miss` (`~18.6 ms`) shrinks by `>=28%` OR combined `cpu_miss` + `lm_head`/`non_expert`/hit-rate gains stack multiplicatively without swap/thermal throttling |
| **Prefill `500+ tok/s`** | **`2.00 ms/tok`** | `Gemma PP45` `21.47` · `PP512` `22.62` · `PP4096` **`14.16 ms/tok`** · (`Qwen4 c4096/p512` **`7.47 ms/tok`**) | **`12.16–20.62 ms/tok`** (Gemma) · `5.47 ms/tok` (Qwen4) | **`7.08×–11.31×`** (Gemma) · `3.73×` (Qwen4) | **Infeasible under current CPU-MoE decode placement on 36.7 GB/s DDR4 + Gen3 x4 PCIe** (see §4.2 math); `500+ tok/s` is already **exceeded** on VRAM-resident models (`OLMoE 2,305`, `Qwen3.5 8,128`, `Qwen2.5 13,954`) |

---

## 3. Separate Quantification of All 13 Roofline Terms

*(Reference anchor: `Gemma-4-26B Q4_0` Z6.7 `poll=5, rp=0, ec=lfu, ec_cap=400, hit=0.4085` unless noted; dense `Qwen2.5-0.5B` P9 shown for contrast.)*

| # | Term | Quantified Value on Reference Host | Epistemic Tag | Source / Formula |
|---:|---|---|---|---|
| 1 | **Theoretical memory BW ceiling** | GPU GDDR6: `192.03 GB/s` · Host DDR4-3200 dual-ch: `51.2 GB/s` · PCIe Gen3 x4 raw: `3.938 GB/s` (`3.2` est) · SATA SSD: `~0.50–0.55 GB/s` | `[ESTIMATED]` | `p9_hardware_roofline.json`; `gpu.rs:162-169`; `adaptive.rs:28` |
| 2 | **Achieved bandwidth** | GPU DRAM read: `187.27 GB/s` (synth), `142.23 GB/s` (`75.9%`, Qwen2.5 F16), `115.27–116.40 GB/s` (`61.6–62.2%`, Q4_K_M/Q4_0) · Host DDR4: `36.05–36.71 GB/s` (`bandwidth.rs`), `42.2 GB/s` (v08 4T) · **MoE `mul_mat_id` DDR4: `~18.2 GB/s`** (`~50%` of `36.7`, `adaptive.rs:37`) · PCIe H2D: `3.14 GB/s` | `[VERIFIED]` | `G3P_FINAL_REPORT.md:118-125`; `adaptive.rs:37`; `v08_bandwidth_census.md` |
| 3 | **Active parameter bytes / tok** | `Qwen2.5-0.5B`: `991.75 MB` (F16), `349.75 MB` (Q4_0), `395.40 MB` (Q4_K_M @ `256p`) · `Gemma-4-26B`: `13.45 GiB` total, `12,251.2 MiB` routed experts (`~3.19 MiB/exp` across `3,840` = `30×128` `[INFERRED]`; note `ΔKV=320 MiB / Δec_cap=96 = 3.33 MiB/slot` incl. `2%` overhead). **Exact `active_moe_bytes_per_token`** not bundled in Z6 JSONL; at `~18.2 GB/s` & `~18.6 ms` miss (`1 - 0.4085 = 0.5915` miss), implied miss bytes `≈ 338 MB/tok` (`~572 MB/tok` total active experts if `k=8` across 30L? — treat exact `k` & `active_bytes` as `[UNMEASURED]` pending `zwaan inspect`) | `[VERIFIED]` (Qwen2.5) / `[INFERRED]` (`Gemma-4-26B`) | `G3P_FINAL_REPORT.md:120-123`; `gemma26_sweep_compact.jsonl:4,11` |
| 4 | **CPU compute (`sd_cpu_miss_ms`)** | `Gemma-4-26B` Z6.7 `poll=5`: **`14,273–14,483 ms`** total run (`T0`: `21,556–21,845 ms`; `T2pr`: `15,673–15,985 ms`). Assuming `3×256 = 768` decode tokens (`eval_3p.txt`; `z67_poll_ab.jsonl` omits `n_gen`): **`18.58–18.86 ms/tok`** (`62.0%` of `29.99–30.33 ms/tok`!). Check: `tok_ms - miss_ms/768 = 11.41–11.50 ms/tok` invariant across `T2pr` & all 3 `poll=5` runs! | `[VERIFIED]` (total ms) / `[INFERRED]` (per-tok `/768`) | `z67_poll_ab.jsonl`, `z67_matched_main.jsonl`, `z67_gemma_repeat.jsonl` |
| 5 | **GPU compute (non-expert + hits + `lm_head`)** | `Gemma-4-26B`: remaining **`~11.41–11.50 ms/tok`** spans GPU pre-MoE attn/router + shared FFN/hit experts (overlapped portion hidden behind CPU miss!) + post-MoE + **`lm_head Q6_K = 3.24 ms/tok`** (`22%` in Z6.2 `nsys` `[VERIFIED]`) + small sync/act overhead. On `Qwen2.5-0.5B`: **`99.6%`** of steady decode (`2,996 µs` Q4_0, `3,420 µs` Q4_K_M, `6,956 µs` F16) | `[VERIFIED]` (`lm_head`, Qwen2.5) / `[INFERRED]` (Gemma non-miss residual) | `zwaan-z62-expert-residency-checkpoint.md:23`; `G3P_FINAL_REPORT.md:61-76,96` |
| 6 | **PCIe transfer (H2D / D2H)** | Steady decode split-tier: tiny pinned activation+topk D2H & miss_sum H2D per MoE layer (`30L`, `~10–50 KiB/layer` ≈ `<0.5–1.0 ms/tok` payload + latency `[INFERRED]`). Background promotion DMA (`stream=15`): **`35.03 ms` total overlapped** in Z6.2 `nsys` (`~0.05 ms/tok` amortized if over 700+ toks!). Dense `Qwen2.5`: `8 B` greedy D2H (`6.25 µs` pinned) vs `608 KiB` logits (`217.7 µs` pinned, eliminated by B3) | `[VERIFIED]` (`stream=15`, `p9`) / `[INFERRED]` (per-layer split act) | `zwaan-z62-expert-residency-checkpoint.md:23`; `p9_hardware_roofline.json` |
| 7 | **Expert cache misses** | `Gemma-4-26B` (`ec_cap=400`, `400/3840 = 10.4%` of experts): **`hit=0.4085`**, **`miss=0.5915`** (`~4×` better than uniform random `10.4%` due to routing skew!). `rp=1 ec=460`: `hit=0.4126`. `c16384/p4096` (`ec=348`): **`ec_hit_rate=0.1187`** (prefill-dominated!). `OLMoE` (`ec=1024`): `hit≈1.0` (`50.08 -> 195.12 tok/s`) | `[VERIFIED]` | `z67_poll_ab.jsonl`; `gemma26_sweep_compact.jsonl:4`; `REPORT.md:99` |
| 8 | **Storage reads** | Warm `Gemma-4-26B rp=0`: **`0–22 majflt`**, `0.05 GB` read (`repack_off` normal) → **`~0.00 ms/tok`** on steady decode. Cold `repack_on_a2`: `10.7–32.2 GiB` SSD read (`majflt` up to `681,847`, `load=126.6s`). `Qwen4-35B-A3B` warm `c4096/p512`: `4.89 MiB` SSD (`DEFAULT_PLE_COLD_BATCH_16_MS = 1.50 ms` model constant, `adaptive.rs:42`) | `[VERIFIED]` (totals) / `[ESTIMATED]` (PLE cold ms) | `REPORT.md:88,135-151`; `z67_poll_ab.jsonl` |
| 9 | **Synchronization** | `Gemma-4-26B`: **`31.0 syncs/tok`** (`Z6.2 nsys`, ~1 per MoE layer + final `lm_head`/argmax). Persistent thread pool `poll=5`: **`22.6k–23.6k nvcsw`** vs `poll=0` **`105k–109k nvcsw`** (`4.7×` fewer voluntary context switches -> `-3.4..-4.8 s` saved on `sd_cpu_miss_ms`!). Note `poll=5` -> `0` at `t=8` prevented `3,201 ms` p99 tail cliff | `[VERIFIED]` | `zwaan-z62-expert-residency-checkpoint.md:23`; `z67_poll_ab.jsonl`; `REPORT.md:112-113,123` |
| 10 | **Kernel launch overhead** | Empty CUDA launch: **`2.642 µs`** · 200-node CUDA Graph replay: **`103.87 µs` (`0.52 µs/node`)**. Z6.2 `nsys`: `7,456 cudaGraphLaunch` (`zwaan_moe_split_exec.h:309`: fused subgraphs cut `121 -> 61` launches/tok -> **`~0.16–0.3 ms/tok`** graph replay overhead vs `~0.5–1.5 ms` eager) | `[VERIFIED]` (microbench) / `[INFERRED]` (per-tok graph cost) | `p9_hardware_roofline.json`; `zwaan_moe_split_exec.h:309` |
| 11 | **Prefill batch efficiency** | Dense GPU (`Qwen2.5 Q4_0`): `13,868 tok/s` (`0.072 ms/tok`, `p256` warm) — **high** compute reuse. MoE VRAM-fit (`OLMoE`): `2,265–2,305 tok/s` (`p512`). MoE host-expert (`Gemma-4-26B`): `44.2 tok/s` (`p512`) / `70.6 tok/s` (`p4096`) — **low** because birthday-paradox `f_uniq = 1 - (1 - k/E)^B` activates **nearly 100% of `11.964 GiB` (`12,251.2 MiB` = `12.846 GB`) experts** across `B=64..512`, forcing streaming/DDR reads of the entire weight file (`12.846 GB / 36.7 GB/s = 350 ms` per chunk floor → `1.53 tok/s` @ `B=1`, `~150–1,500 tok/s` *only* if `B >= 512` and 100% compute/DDR-saturated!) | `[VERIFIED]` (measured tok/s) / `[INFERRED]` (chunk physics) | `REPORT.md:74,99,123`; `zwaan_adaptive_exec.h:134-136` |
| 12 | **KV bandwidth** | `Qwen2.5-0.5B Q4_K_M`: `256p->1024p` (`+9.4 MB/tok`) adds only `0.066 ms/tok`; `512->8192` (`12->99 MiB`): `329.8 -> 278.7` (`f16`, `+0.57 ms/tok`). `Gemma-4-26B` SWA ring caps SWA layers; global layers grow `63.4 MiB (512)` → `799.6 MiB (32K, q8_0)`. At `32K` `q8_0`, KV read on GPU (`187.3 GB/s`) is `~4.3 ms/tok` if full `800 MiB` scanned `[ESTIMATED]`, but only `~0.1–1.1 ms/tok` at `ctx=512..2048` (`63–200 MiB`) | `[VERIFIED]` (sizes & Qwen2.5 scaling) / `[ESTIMATED]` (Gemma 32K KV ms) | `issue96_ctx_scaling.jsonl`; `gemma26_sweep_compact.jsonl` |
| 13 | **Thermal throttling** | **CPU (`i5-11300H`):** ALL clean Z6.7 `Gemma-4-26B` runs hit **`93–97 °C` peak** (`temp_start=53–55 °C`, `cool_wait_s=2–30 s`)! `g26_rp0_lfu_TP_t4` spiked to **`97 °C`** (`temp_end=94 °C`, `p99=597.6 ms`, `22.12 tok/s` vs `33.11` clean). `g26_pp512` hit **`98 °C`**. **GPU (RTX 3050 Ti):** C1 dense stayed `42.5 -> 67.2 °C` (`75.7 °C` max, `1935 MHz` boost, **0 throttling**); `OLMoE gpu` `63–68 °C` | `[VERIFIED]` | `z67_matched_main.jsonl:3`; `z67_poll_ab.jsonl`; `z67_t8_pp512_ab.jsonl:4-5`; `G3P_FINAL_REPORT.md:41` |

---

## 4. Critical-Path Overlapped Timeline & Exact Amdahl Math

### 4.1 `Gemma-4-26B` Split-Tier Decode Critical Path (`30.0 ms/tok` @ Z6.7 `poll=5, rp=0, ec=400, hit=0.4085`)

Per MoE layer (`30` layers, `~0.88 ms/layer` avg excluding `~3.5 ms` `embd + lm_head + argmax`), GPU and CPU overlap inside the split executor (`zwaan_moe_split_exec.h:31-49`):

```text
Time (ms) within 1 decode token (~30.0 ms total, NOT drawn to scale for tiny D2H/H2D):
0.0                                                                       26.5       30.0
|--[embd H2D]--+-- Layer 0 .. Layer 29 (x30, ~0.88 ms/layer avg) ----------+--[lm_head+argmax]--|
               |                                                           |   3.24 ms Q6_K     |
               | Per-layer timeline (~0.88 ms avg):                        |   + ~0.26 ms sync  |
               | GPU: [pre_moe attn+router]--[shared_ffn + hit_exp]--[wait]--[post_moe]         |
               | Xfer:                     [D2H]          [H2D miss_sum]                        |
               | CPU:                       [==== mul_mat_id miss (~0.62 ms/L) ====]            |
               | BG DMA (stream=15, async): [~~~~ LFU promo H2D (~0.05 ms/tok amort.) ~~~~]     |
```

**Critical-path (NO double-counting!) equation per token:**
$$T_{\text{tok}} = T_{\text{embd}} + \sum_{l=0}^{L-1} \Big( T_{\text{pre\_moe},l} + T_{\text{d2h},l} + \underbrace{\max\!\big(T_{\text{gpu\_branch},l},\; T_{\text{cpu\_miss},l}\big)}_{\text{overlapped — NEVER summed!}} + T_{\text{h2d},l} + T_{\text{post\_moe},l} \Big) + T_{\text{lm\_head}} + T_{\text{sync\_tail}}$$

- **`[INFERRED]` Measured regime on `Gemma-4-26B` (`hit=0.4085`):** `sd_cpu_miss_ms / 768 = 18.58–18.86 ms/tok` (`0.62 ms/layer`) is **`> T_gpu_branch`** on most partial-hit layers — meaning the **GPU sits idle waiting for CPU miss experts**! Therefore:
  - `T_cpu_miss` (`18.58 ms`, `f = 0.620`) is **on the critical path**.
  - `T_gpu_branch` (`shared_ffn + hit_experts`) is **mostly hidden** inside `max(T_gpu_branch, T_cpu_miss)` (speeding up `T_gpu_branch` alone yields **~0 ms** until `hit_rate` rises enough that `T_gpu_branch > T_cpu_miss`!).
  - Non-overlapped remainder = `29.99 - 18.58 = 11.41 ms/tok` (`f = 0.380`), comprising `lm_head Q6_K` (`3.24 ms`, `f = 0.108` `[VERIFIED]`) + `30× (pre_moe attn/router + D2H + H2D + post_moe + 1 sync)` (`~8.17 ms`, `0.27 ms/layer` `[INFERRED]`).
  - Background `stream=15` promo DMA (`35.03 ms` total) is **asynchronous and hidden** — counted as `0 ms` on decode critical path *unless* it contends on PCIe/VRAM with `D2H/H2D` packets or saturates DRAM reads.

### 4.2 Exact Amdahl & Multiplicative Decode Budget (Anchor: `30.202 ms/tok` = `33.11 tok/s` Mean Span)

Required speedup to hit **`25.00 ms/tok` (`40.0 tok/s`)**: **`S_req = 30.202 / 25.000 = 1.2081×`** (must remove **`5.202 ms/tok`** of **critical-path** time; minimum serial fraction `f_min = 0.1723` even at `k → ∞`).

Using exact Amdahl $S(f, k) = \frac{1}{(1 - f) + f / k}$ on single levers (base `29.994 ms/tok` `poll_5` where `miss = 18.58 ms`, `lm_head = 3.24 ms`, `other_serial = 8.17 ms`):

| Isolated Lever | Serial Fraction `f` | Local Speedup `k` | Amdahl `S` | New `ms/tok` | New `tok/s` | Critical-Path Saved | Hits `25 ms/tok` Alone? |
|---|---:|---:|---:|---:|---:|---:|---|
| Speed up `cpu_miss` only (e.g. better DDR eff / repack / ISA) | `0.619` | `1.25×` | `1.141×` | `26.28` | `38.05` | `3.72 ms` | NO (`-1.28 ms` short) |
| Speed up `cpu_miss` only | `0.619` | **`1.39×`** | `1.210×` | **`24.78`** | **`40.35`** | `5.21 ms` | **YES** |
| Raise `ec_hit_rate` `0.4085 → 0.550` (constant miss cost/exp) | `0.619` | `1.314×` | `1.174×` | `25.55` | `39.14` | `4.44 ms` | NO (close; watch `gpu_branch` flip!) |
| Raise `ec_hit_rate` `0.4085 → 0.600` (check GPU crossover!) | `0.619` | `1.479×` | `1.251×` | **`23.98`** | **`41.70`** | `6.01 ms` | **YES** (only if `T_gpu_branch` stays `< T_cpu_miss`!) |
| Optimize `lm_head Q6_K` only (e.g. `Q4_K`/`Q4_0` or partial vocab) | `0.108` | `2.00×` | `1.057×` | `28.37` | `35.24` | `1.62 ms` | **NO** (`k=∞` caps at `37.38 tok/s`) |
| Eliminate `sync + graph launch` overhead (`~1.5 ms`) | `0.050` | `2.00×` | `1.026×` | `29.24` | `34.20` | `0.75 ms` | **NO** |

**Valid non-overlapped stacked path to `25.0 ms/tok` (multiplicative/serial-term budget, NOT linear % sum):**
- Path A (no extra RAM / `rp=0`): `cpu_miss` `18.58 → 14.3 ms` (`1.30×` via `hit 0.41→0.50` = `-2.87 ms` **plus** `~9.9%` CPU kernel/shared-act-quant lift on remaining miss = `-1.41 ms`, so `18.58 - 2.87 - 1.41 = 14.30 ms`; checking `T_gpu_branch` stays hidden) **+** `lm_head Q6_K` `3.24 → 2.40 ms` (`-0.84 ms`, e.g. faster kernel or smaller head quant if quality passes) **+** `sync/D2H/H2D` batching `-0.3 ms` ⇒ `14.30 + 2.40 + 7.87 =` **`24.57 ms/tok` (`40.7 tok/s`)**.
- Path B (`rp=1` only on ≥64 GiB RAM or swap-free hosts): `rp=1` reduced `sd_cpu_miss_ms` from `20.41 → 16.89 ms/tok` (`1.208×` with unmatched `ec=460`, `z67_gemma_repeat.jsonl`) — still requires additional `~1.8 ms/tok` from `lm_head` / hit-rate / thermal headroom to cross `25.0 ms/tok`.
- **Thermal caveat:** Any optimization raising CPU power draw risks triggering the `95–98 °C` thermal knee already observed (`z67_matched_main.jsonl:3`), erasing `10–33%` of sustained throughput!

### 4.3 Prefill `500+ tok/s` (`2.00 ms/tok`) Physics Reality Check

For `Gemma-4-26B` (`12,251.2 MiB` = `11.964 GiB` = `12.846 GB` experts across 30L) with `3.79 GiB` VRAM:
- **Chunked DDR4 floor:** If a prefill batch of `B` tokens activates `f_uniq ≈ 1.0` of all experts (`B = 512`, `k/E = 8/128` ⇒ `1 - (1 - 8/128)^512 = 1.0000`), reading `12.85 GB` once from DDR4 at `36.7 GB/s` takes **`350 ms` minimum** (`0.68 ms/tok`), and at `~18.2 GB/s` MoE efficiency takes **`706 ms`** (`1.38 ms/tok`) — *before* `pre_moe`, non-expert GPU weights, attention, and CPU compute FLOPs (`~2 × 4B × 512 = ~4.10 TFLOPs` active MoE, not `26.6 TFLOPs` total!).
- **CPU FLOP ceiling check:** At `250–500 GFLOP/s` (`0.25–0.50 TFLOP/s`) effective on 4C Ice Lake AVX-512 VNNI (`[ESTIMATED]`), `~4.10 TFLOPs` active takes **`~8.2–16.4 s` (`16.0–32.0 ms/tok`)** — *correcting the prior `26.6 TFLOPs` total-param and `1000×` `ms`/`s` errors; consistent with measured `PP512 = 44.2 tok/s` (`11.58 s`, `22.62 ms/tok`)* — **plus** `dequant`/quantize, **plus** if streamed over PCIe Gen3 x4 (`3.14 GB/s`), `12.846 GB / 3.14 GB/s =` **`4,091 ms` (`7.99 ms/tok` hard PCIe wall!!)**.
- **Verdict on `500 tok/s` prefill for `Gemma-4-26B` (strategy-scoped per `D-06`):** Under the **current unamortized PCIe Gen3 x4 full-expert streaming strategy**, `12.846 GB / 3.14 GB/s = 4,091 ms` (`>= 7.99 ms/tok` vs `2.00 ms/tok` budget = `4.0×` over budget) prevents `500 tok/s`. **Do NOT treat this limitation of the current execution strategy as a universal physical impossibility.** `500+ prefill tok/s` is preserved as an **exploratory stretch target** for `Z10-B.4` (`12-research-decision-ledger.md#D-06`), which must re-evaluate alternative execution strategies including in-place CPU-DDR batched prefill (`B >= 512`, `n_threads = phys..logical`, `poll=0`; note `PP4096` currently reaches `70.6 tok/s = 14.16 ms/tok` `[INFERRED]`), layer-major processing, batching, expert reuse, and transfer amortization without fabricated claims or unsafe resource behavior.

---

## 5. Benny Labs (`§9.3`) Expert-Residency Analytical Framework

*(Attribution: Benny Labs community feedback, `docs/plans/z7-architecture-contracts.md:331-350`. Current status: **`NOT_RUN`** for the 4-way matched-capacity generalization sweep.)*

### 5.1 Promotion Breakeven Inequality (`t_transfer < t_saved_compute`)

Promoting one cold expert of size $S_{\text{exp}}$ (bytes) over PCIe H2D bandwidth $B_{\text{pcie}}$ into a VRAM slot (replacing a colder resident victim) only yields net decode savings if it avoids $M$ future CPU misses before eviction:

$$t_{\text{transfer}} = t_{\text{dma\_lat}} + \frac{S_{\text{exp}}}{B_{\text{pcie}}} \quad < \quad M \cdot \Big(\underbrace{\frac{S_{\text{exp}}}{B_{\text{ddr,moe}}} - \frac{S_{\text{exp}}}{B_{\text{vram,eff}}}}_{\Delta t_{\text{compute\_saved\_per\_hit}}}\Big) - t_{\text{victim\_regret}}$$

Plugging verified reference host bandwidths (`B_pcie = 3.14 GB/s`, `B_ddr,moe ≈ 18.2 GB/s`, `B_vram,eff ≈ 115 GB/s`, `S_exp ≈ 3.19 MiB = 3.34 MB` `[INFERRED]`):
- **Transfer cost (background async, or serial if blocking):** $t_{\text{transfer}} \approx 3.34 / 3140 = \mathbf{1.06\text{ ms}}$ (even ignoring launch/wait latency).
- **Saved critical-path time per future hit (while CPU-miss-bound):** $\Delta t_{\text{hit}} \approx 3.34/18200 - 3.34/115000 \approx \mathbf{0.155\text{ ms/hit}}$ (full savings `0.184 ms/hit` if GPU branch is completely hidden behind remaining CPU misses in the same layer!).
- **Exact breakeven reuse count $M^*$ (if transfer sits on critical path):** $M^* = 1.06 / 0.155 \approx \mathbf{6.9\text{ hits}}$! Even if DMA is **100% hidden** on `stream=15`, evicting a slot with residual hit rate $p_{\text{victim}}$ costs PCIe bandwidth contention and churn regret — **explaining why dynamic LRU & uncached Markov decode prefetch were rejected on Gen3 x4 (`zwaan_expert_cache.h:14`)**, and why Zwaan's decayed LFU (`zwaan_expert_cache.h:303-307`) enforces strict admission hysteresis (`lfu_decay=0.995`, `lfu_hysteresis=1.15`, `lfu_min_admit_score=1.5`, `lfu_cooldown_tokens=8`, `lfu_max_promos_per_tok=2`).
- **PCIe scaling note:** On **Gen4 x16** (`~25 GB/s`), $t_{\text{transfer}} \approx 0.13\text{ ms}$ → $M^* < 1$ hit! On-demand promotion flips completely from *anti-pattern* to *viable* above ~`18 GB/s` PCIe.

### 5.2 Phase-Separated Dynamics & Validation Matrix (Queued Z7.6/Z10.6)

| Measurement Axis | Mandatory Protocol Rule (`z7-architecture-contracts.md §9.3`) |
|---|---|
| **Prefill vs Decode hit rates** | NEVER blend into one number! Look at Z6 evidence: `Gemma-4-26B` decode `ec_cap=400` hits **`0.4085`**, while `c16384/p4096` (`ec_cap=348`) hits only **`0.1187`** (prefill sweeps almost all experts uniformly!). |
| **Per-layer & reuse-distance dist.** | Opt-in/off-hot-path telemetry capturing per-layer hit/miss %, skew (Gini/entropy of expert counts), promotion/eviction counts, cold-start trajectory vs steady state, and reuse-distance CDF (checking whether evicted experts re-enter within `<50` tokens). |
| **Matched-capacity 4-way arms** | Identical `ec_cap`, model SHA-256, quant, ctx, threads, HW state: **(1)** Static pinning (`ARGETRC v1`), **(2)** Adaptive LFU (`ExpertCacheMode::Lfu`), **(3)** Frozen domain-profile, **(4)** Domain-profile + adaptive updates (`lfu_warm_start=true`). |
| **Disjoint SHA-256 dataset hygiene** | `profile_prompt_set_sha256`, `eval_in_domain_sha256`, and `eval_out_of_domain_sha256` MUST be **strictly pairwise disjoint** (zero prompt leakage). Enforce via `serving_ext.rs` digest check (bug fix queued in `z77-fix`). |
| **Generalization & cost-benefit** | Report **both** held-out in-domain and OOD deltas alongside `h2d_bytes`, `d2h_bytes`, `transfer_ms`, and `saved_compute_ms`. Unrun arms stay `"status": "NOT_RUN"` with `null` fields. |

---

## 6. Nootxlm (`#38`) Gap Analysis & Long-Context State-Reuse Benchmark (`#39`)

### 6.1 `#38` Automated 6-Session Alternating `Z,R,Z,R,Z,R` Harness Gaps

- **Already shipped (`6c909ff7`):** Attributed Apache-2.0 protocol + verbatim run sheet (`docs/benchmarks/nootxlm-matched-comparison-protocol.md`); additive schema `zwaan.nootxlm.serving.v1` (`rust/crates/zwaan-cli/src/bench_report/serving_ext.rs`, PR `#109`).
- **Exact gaps remaining to close `#38`:**
  1. **No turnkey CLI runner** in `tools/` or `zwaan-cli` executing 6 alternating `Z,R,Z,R,Z,R` sessions from disk-stored P1–P4 prompts (`%%%` delimiter, P4 built programmatically as `12× P3` + question).
  2. **Cold-start parity disclosure:** Protocol specifies reboot-cold (`3` cold starts/engine, `60 s` settle); Z6 local runs used fresh-process/`posix_fadvise(DONTNEED)`-cold (`REPORT.md:36`) — harness must label `cold_mode: "reboot" | "fadvise" | "fresh_process"` explicitly.
  3. **Recursive PID-tree RSS/PSS + thermal/clock/power sampler** every `100 ms` (documenting sub-interval dip caveat; Z6 measured `-1.90%` overhead, `REPORT.md:154`).
  4. **Early-EOS & first-divergence logit diagnostics:** In Z6.6 `gemma26_nootxlm_summary.json`, `P1` stopped at `R=3` tok vs `Z=256` tok (`first_diff=2`), `P2` at `R=89` vs `Z=256` (`first_diff=41`) — harness must emit exact `span_tokens`, stop timestamps, `prompt_ids_match`, and top-k/margin at first divergence.
  5. **`serving_ext.rs` validation nits** (handled by `z77-fix`): `scrub_text` + enforcing `eval_in_domain != eval_out_of_domain` digest inequality.
  6. **Independent second-reader reproduction** by `@nootxlm` once harness ships.
  7. **`D-11` Sequence Validation extension (`12-research-decision-ledger.md#D-11`, crediting `nootxlm`):** Extend `#38` (zero duplication) with Experiments A–D (accumulated pressure `>=3` cold starts, controlled recovery, matched-capacity repacking, 8 mixed workload transitions), 13 sequence-level metrics (separating measured/estimated/unavailable), observed-vs-enforced safety distinctions, raw/failed/aborted retention, and the 6-factor falsifiable sequential-repacking hypothesis (`Z10-B.8` formal release gate).

### 6.2 `#39` Long-Context `2K–64K` State-Reuse Benchmark Design

*(Current status: only short `256+32` prefix fork measured in `z7-final-report/REPORT.md:99-117`: CPU `7.26×` warm TTFT `230.85` vs `1675.18 ms`, GPU `chk=0` `2.77×` warm TTFT `7.96` vs `22.02 ms`, `0.049 ms` fork overhead; `chk=1` adds `17.0 ms` GPU→host readback!)*

- **Context tiers:** `2K`, `8K`, `16K`, `32K`, `64K` (mark VRAM-exceeding `32K–64K` MoE/hybrid tiers **`NOT_RUN`** with exact required VRAM/RAM — never coerce to `0`).
- **7 mandatory scenario arms per tier:** (1) First cold doc, (2) Second identical hit, (3) Repeated N-turn hit, (4) Modified-suffix partial hit (measure COW copy bytes), (5) Incompatible identity rejection (model/tokenizer/KV/FA/isolation_domain mismatch), (6) Host-tier ↔ device-tier lossless migration (sync vs future async), (7) Cold restore vs warm in-memory reuse.
- **Hit-rate economics (`8%` realistic vs `100%` best-case, NEVER report `100%` alone!):**
  $$T_{\text{amort}}(h) = (1 - h) \cdot (T_{\text{prefill}} + T_{\text{miss\_lookup}} + T_{\text{insert}}) + h \cdot (T_{\text{lookup}} + T_{\text{restore}} + T_{\text{suffix\_prefill}} + T_{\text{cow}})$$
  Illustrative break-even check (`[ESTIMATED]` from Z7 `256+32` `0.05 ms` warm fork vs `14–22 ms` cold prefill; at `16K` cold GPU prefill `~1–2 s` on `Qwen2.5/3.5`, host-restore over Gen3 x4 for `199 MiB` KV takes `66.45 ms` (`199 MiB / 3.14 GB/s`)): at `h = 0.08`, max end-to-end TTFT speedup is bounded by Amdahl to **`1 / (0.92 + 0.08·r) <= 1.087×` (+8.7%)**, whereas at `h = 1.00` it reports `1/r` (e.g. `15–30×`!). Reporting amortized `8%` vs `100%` side-by-side prevents misleading benchmark headlines.
- **Required emitted fields:** `hit_rate`, `compatible_hit_rate`, `miss_overhead_us`, `prep_us`, `lookup_us`, `restore_us`, `eviction_us`, `cow_copies`, `cow_bytes`, `h2d_bytes`, `d2h_bytes`, `cold_ttft_ms`, `warm_ttft_ms`, `amortized_e2e_ratio_vs_cold`.
