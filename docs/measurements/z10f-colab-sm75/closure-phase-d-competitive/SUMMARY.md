# Phase D Competitive Benchmark — Colab Tesla T4 SM75 (Partial: `SESSION_DEAD` in `6b`)

- **Environment:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`, `zero_competitor_claims: true`)
- **Note:** `100 tok/s` is a research target only; native and speculative metrics remain strictly separated.
- **Run:** `task-1188` | session `zwaan-z10f-phase-d-sm75` | runner `34f088e908b9b7f8089ed2c49fe148f4e063fbb5` | base `3d60d24820b1325542eaadf699eb4ba87d0e970f` | engine tree `5d0105349cc758b67bcfa8357b3fd681c6c2249f`
- **Hardware:** Tesla T4 (SM 7.5, 15360 MiB total / 14913 MiB free, driver 580.82.07, CUDA 13.0.88), Intel Xeon @ 2.00 GHz (8 vCPU, AVX-512F/BW/VL, no VNNI), 50.99 GiB RAM, 235.57 GiB free disk, g++ 13.3.0
- **Outcome:** **`SESSION_DEAD`** (`error: "session vanished"`) at `24m10s` while inside `sec_6b_spec_matrix` (`closure_hb.json` last phase: `sec_6b_spec_matrix`, `phase_d_result.json` status: `IN_PROGRESS`, `sec_6b_spec_matrix: null`). All of `6c` HF probe and `6a` (`olmoe`, `modernbert`, `ec_sweep`, `trunk_layers_check`, `qwen4_zwaan`, `qwen4_llama`) completed and synced before the drop.

## CU Accounting & Termination

- Prior R3 end balance: `997.13 CU` | Delayed billing settle: `0.18 CU` (`997.13 -> 996.95`)
- Run `task-1188`: `996.95 -> 996.23 CU` (**delta `0.72 CU`**)
- Cumulative F1 delta: `7.52 + 0.18 + 0.72 = 8.42 CU`
- `host_outcome_session_terminated`: `false` (`SESSION_DEAD`)
- Live post-drop verification (`2026-12-28T21:14+03:00`): `No active sessions found on server.`, `Active assignments: 0`, `Usage rate: 0.00/hr`

## Section 6a — `olmoe_q40` (`K==1`, `ec_slots=256`)

- Model: `allenai/OLMoE-1B-7B-0924-Instruct-GGUF @ 02ab6ea6894a8418eb14f6d8ee1bfb08bd298080`, `olmoe-1b-7b-0924-instruct-q4_0.gguf` (`3928037856 B`, sha256 `361e8d83f0820e50d0ed1a13b10586ed9f476d99dcaf6aafd14f07e11840b22b`)
- Status: **`OK`** (`rc=0`, `n_layers=16`, `ec_cap=256`, `ec_res=62`, `ec_arena_mib=864`, `ec_hit_rate=0.164567`, `ec_promo_amortization=10.5323`, `ec_promo_budget=2 adaptive`, `ec_event_count_allocated=120`, `ec_owner_violations=0`, `swap_delta_mib=0`)
- Cold-start single trial (`ctx=512, pp=64, gen=32`): decode `7.2030 tok/s`, `itl_p50=20.113 ms`, `itl_p95=22.7359 ms`, `itl_p99=2598.49 ms`, `ttft=93385.9 ms` (`prefill=0.6853 tok/s`, cold page-in outlier), `vram_delta=1254 MiB`, `rss=4730.32 MiB`.

## Section 6a — ModernBERT

| Checkpoint | Rev / Size / SHA256 | CPU | GPU | Notes |
|---|---|---|---|---|
| `cstr/gte-modernbert-base-GGUF` (`gte-modernbert-base-q8_0.gguf`) | `3ab6878f...` / `159660096 B` / `581c00ab...` | **`LOAD_FAIL`** (`rc=1`) | n/a | Non-standard `enc.0.*` / missing `feed_forward_length` (`nf=0, nt=181`) — expected negative |
| `ChrisGVE/gte-modernbert-base-Q8_0-GGUF` (`gte-modernbert-base-Q8_0.gguf`) | `63545771...` / `160208064 B` / `ddae471b...` | **`OK`** (`rc=0`, `arch=2, cols=768, finite=true, norm=1.0, e0=0.046058, e1=0.05475`) | **`OK`** (`rc=0`, `arch=2, cols=768, finite=true, norm=1.0, e0=0.036394, e1=0.063074`) | Standard format loads & runs on both CPU and GPU; note `e0`/`e1` CPU-vs-GPU drift (`0.046058` vs `0.036394`, `0.05475` vs `0.063074`) — parity follow-up warranted |

(`keisuke-miyako/modernbert-embed-base-gguf` returned HTTP `401`.)

## Section 6a — `Qwen4-35B-A3B UD-Q4_K_M` `trunk_layers_check` & `ec_slots` Sweep (C1a Pacing Check)

- Model: `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad` (`23664328800 B` + `11520258240 B`, sha256 verified in `phase_d_result.json`)
- `trunk_layers_check`: **`PASS`** (`n_layers=40, offloaded_layers=40, n_experts_used=8, active_cpu_experts_no_cache=320.0`)
- Sweep (`ctx=512, pp=64, gen=32`, single warm trial):

| `ec_slots` | `ec_cap` | `ec_res` | `arena MiB` | `free_post_init MiB` | `decode tok/s` | `prefill tok/s` | `ttft ms` | `itl_p50 / p95 ms` | `hr` / `b_hr` | `promo_B` / `dma ms` | `budget` | `ev_alloc` / `init ms` | `owner_viol` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `off` | n/a | n/a | n/a | n/a | `16.5061` | `56.0703` | `1141.42` | `58.11 / 71.46` | `0.0 / n/a` | n/a | n/a | n/a | n/a |
| `0` (auto) | `5238` | `310` | `9829.24` | `2237.81` | **`11.6535`** | `54.5143` | `1174.00` | `80.35 / 129.41` | `0.2873 / 0.2744` | `290193408 / 136.811` | `5 adaptive` | `586 / 2.84` | `0` |
| `2048` | `2048` | `310` | `3842.95` | `8223.81` | **`16.2774`** | `40.6538` | `1574.27` | `60.47 / 73.52` | `0.2873 / 0.2744` | `290193408 / 96.670` | `5 adaptive` | `586 / 2.723` | `0` |

- **Gate result (C1a pacing):** C1a substantially reduced `ev_alloc` (`2091 -> 586`), `init_ev_ms` (`20.87 -> 2.84 ms`), `budget` (`11-20 -> 5`), and `promo_B` (`1.01-1.09 GB -> 290 MB`), lifting `ec_slots=0` from R3 `9.83` to `11.6535 tok/s`. **However, `ec_slots=0` STILL regresses `-28.4%` vs `2048` (`-29.4%` vs `off`)**, triggering `selected_ec_slots=2048` (`fallback_auto_regressed (d0=11.65 < 0.85*16.28)`). Both `0` and `2048` had identical `res=310, hr=0.287298, promo_B=290193408, ev_alloc=586`, and `promo_dma_ms` differed by only `40.1 ms` total (~`1.3 ms/tok`), whereas `itl_p50` jumped `+19.9 ms/tok` (`60.47 -> 80.35 ms`) while `vram_delta` jumped `6586 -> 12572 MiB` (`free_post_init` `8224 -> 2238 MiB`). This points to VRAM-headroom / large-arena effect rather than cold promotion burst alone.

## Section 6a — Matched Native `Qwen4-35B-A3B` vs `llama.cpp 1579b02 --cpu-moe`

All Zwaan runs used `ec_slots=2048`, `swap_delta_mib=0`, `ec_owner_violations=0`, `prompts_match: true`, `gen=32`.

| `allocated_n_ctx` | `real_filled_ctx_tokens` | Zwaan cold `dec / pp` | Zwaan warm `dec` trials (mean) | Zwaan warm `pp` mean (`ttft` mean) | Warm `hr / b_hr / amort` | `llama oo=0` `dec / pp` | `Δ dec vs oo=0` | `oo=0` greedy parity | `llama oo=1` `dec / pp` | `Δ dec vs oo=1` | `oo=1` greedy parity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `512` | `64` | `14.8801 / 37.7138` | `18.3289, 14.8282, 15.4861` (`16.2144`) | `50.5900` (`1334.89 ms`) | `0.5261 / 0.5039 / 33.48x` | `13.064 / 6.896*` | **`+24.1%`** | `False (prefix=0)` | `14.261 / 0.727*` | `+13.7%` | `False (prefix=6)` |
| `2048` | `256` | `10.9676 / 26.6483` | `10.1930, 11.5823, 15.5491` (`12.4415`) | `64.6283` (`4000.88 ms`) | `0.4085 / 0.3905 / 26.29x` | `14.007 / 53.356` | **`-11.2%`** | `False (prefix=3)` | `15.081 / 87.190` | `-17.5%` | `False (prefix=0)` |
| `8192` | `512` | `13.7237 / 36.5807` | `16.7595, 18.6081, 18.9659` (`18.1112`) | `74.4931` (`6881.54 ms`) | `0.6642 / 0.6454 / 42.41x` | `12.695 / 73.269` | **`+42.7%`** | **`True (32/32)`** | `15.259 / 150.751` | `+18.7%` | `False (prefix=1)` |

- `*` First-run `llama_ref` prefill outliers (`oo=0`: `ttft=9280.1 ms`, `oo=1`: `ttft=88002.9 ms`) are cold initialization/page-cache spikes; do not treat as steady-state prefill speedup.
- `ctx=2048/256` Zwaan warm dipped (`10.19, 11.58, 15.55`, mean `12.4415`, `itl50=95.9 / 91.8 / 58.2 ms`), trailing both `llama` arms; `ctx=8192/512` beat both `llama` arms with `32/32` exact match vs `oo=0`.

## Section 6b — Real `zwaan_spec_session_*` (v2 Ext ABI) Matrix

- **`NOT_CAPTURED` (`SESSION_DEAD`):** Session vanished after `sec_6a_qwen4_llama` while executing `sec_6b_spec_matrix` (`sec_6b_spec_matrix: null`). Zero v2 spec probe rows, zero `NativeMtpDrafter` crash/OOM/divergence evidence collected yet. Requires a dedicated short Session 2 (`--spec-only`, ~15–17 min).

## Section 6c — Live HuggingFace Companion Drafter Metadata Probe

All 6 endpoints returned HTTP `200` (`gated: false` on checked repos):
- `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF` (`sha=18ec66faef5b2ed667ff8811f304ba380c872290`, 5 GGUFs: `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `BF16`).
- `unsloth/Qwen4-35B-A3B-GGUF` (`sha=b068eeccbecff93347583944ec4d42bca763b8ce`): **includes companion `MTP/` GGUFs** (`MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf`, `Q8_0`; `MTP/mtp-Qwen4-35B-A3B-BF16.gguf`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`).
- Public search hits returned for `eagle3 gguf` (e.g., `williamliao/Qwen3-8B-EAGLE3-Speculator-GGUF`, `williamliao/gemma-4-31B-it-EAGLE3-Speculator-GGUF`), `gemma4 assistant gguf` (e.g., `AtomicChat/gemma-4-E4B-it-assistant-GGUF`, `Radamanthys11/Gemma-4-31B-it-assistant-GGUF`), and `qwen4 ple gguf` (e.g., `banyohavlusu23/Qwen4-35B-A3B-PLE-Q8_0-GGUF`, `grapeV-ai/Qwen4-35B-A3B-PLE-GGUF`, `piskle/Qwen4-35B-A3B-PLE-GGUF`).
- Companion benchmark execution: **not run yet** (requires target-pair selection and Session 2 approval).

## Artifacts

- `phase_d_result.json` | `host_outcome.json` | `closure_hb.json` | `src_meta.json` | `cu_accounting.json` | `SUMMARY.md`
