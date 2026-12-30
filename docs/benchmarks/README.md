# Performance & Benchmarks

Canonical hub for Zwaan Inference benchmark methodology, current release measurements, numerical parity limitations, and historical baselines. Every figure reported here traces to a machine-generated ledger under [`../measurements/`](../measurements/README.md) or a release/research validation report.

## Methodology & Reporting Discipline

Full procedures: [methodology.md](methodology.md) and [`nootxlm-matched-comparison-protocol.md`](nootxlm-matched-comparison-protocol.md).

- **Strict engine separation:** Never mix **Native Engine** (zero `libllama`), **Legacy Patched Reference Engine** (historical `llama.cpp` adapter), and **Vanilla Upstream `llama.cpp 1579b02`**.
- **7-dimension reporting:** Every benchmark records hardware, model, quantization, context (`n_ctx` / `pp`), generation length (`gen`), backend, and execution configuration.
- **Cold vs. warm separation:** Dropped page-cache (cold) and RAM-resident (warm) runs are measured and reported separately. Cold prefill can reflect lazy CPU `token_embd` mmap page faults rather than compute throughput; compare combined cold `load + TTFT` alongside raw prefill. Under tight RAM, OS `memory_pressure` can flip execution configurations between cold and warm runs (observed on Qwen4 `UD3.5`).
- **Median vs. mean vs. peak separation:** Multi-trial medians are the primary headline statistic. Means, peaks, ranges/IQRs, and outliers are never substituted silently for medians (for example, Tesla T4 Qwen4 R3 reported `25.50 tok/s` peak vs. `22.47 tok/s` mean; one warm patched-reference Qwen4 P3 trial hit a `35.62 s` swap outlier).
- **Numerical parity limitations:**
  - **Greedy hash vs. margin:** Exact greedy equality does not capture near-tie logit margins under FP16 accumulation or batch-order shifts.
  - **Quantized KV:** Default KV is `f16`. Walsh-Hadamard rotated `q8_0` KV achieved `97.7%` teacher-forced greedy parity on `Qwen2.5-0.5B`; `q4_0` KV remains experimental (`PPL 774.173`, `KL=3.7120`, `Top-1=1/9` on `Qwen2.5-0.5B Q4_K_M` SM 8.6).
  - **SM 7.5 FlashAttention (`#35`) & MMQ (`#36`):** Upstream GGML `fattn-mma-f16` FP16 accumulation causes small-margin row-offset drift (`docs/research/ggml-fattn-fp16acc/`); GGML MMQ triggers `initcheck` uninitialized padding reads (`docs/research/ggml-mmq-initcheck/`).
  - **SM 7.5 `ExpertCache` CUDA-vs-CPU `Q4_0`:** GPU-vs-CPU `Q4_0` numeric baseline differs on SM 7.5 (`ec_all_vs_gpu_ref` matched `48/48` argmax; MoE `ExpertCache` stays off by default unless enabled via `ZWAAN_EXPERT_CACHE_MODE=lfu|static`).
  - **Speculative multi-token verify:** Small-margin drift observed on Qwen4 SM 7.5 (`L>=4/5`), Gemma-4 E2B (`fa=1`), and LFM3 GPU Turn-2 (CPU exact); speculative decoding defaults OFF.
  - **QST activation seam:** Tesla T4 Wave 4 physically confirmed CUDA `Q8_1` vs. CPU `Q8_K` mismatch (`NO-GO`, excluded from engine).

## Current Release Evidence (Native Engine, Zero `libllama`)

### 1. Dense Native vs. Vanilla Upstream `llama.cpp 1579b02` (`Qwen2.5-0.5B-Instruct`)

- **Hardware:** NVIDIA RTX 3050 Ti Laptop GPU (`4 GB` VRAM, SM 8.6), Intel `i5-11300H` (`4` threads), `32 GiB` RAM, Linux `x86_64`
- **Backend / Config:** CUDA (`ngl=99`), FlashAttention ON, symmetric Walsh-Hadamard KV rotation on quantized KV, `n_ctx=2048` (or `4096` for `4096p`), `n_ubatch=512`, `n=5` rotated mirror medians
- **Scope:** Strictly `Qwen2.5-0.5B-Instruct` on RTX 3050 Ti vs. `llama.cpp 1579b02`. Do not extrapolate to larger models, untested GPUs, or newer upstream revisions.
- **Ledgers:** [`../measurements/v3-integration/V3_INTEGRATION_REPORT.md`](../measurements/v3-integration/V3_INTEGRATION_REPORT.md) · [`../measurements/g3p-perf-sprint/G3P_FINAL_REPORT.md`](../measurements/g3p-perf-sprint/G3P_FINAL_REPORT.md)

| Quant / KV / Context (`pp/gen`) | Cache | Vanilla `1579b02` Decode / Prefill | Zwaan Native Decode / Prefill | Decode Delta | Load (Van → Zwaan) | Peak VRAM (Van → Zwaan) | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `F16` / `F16` KV / `256p/64d` | Warm | `138.1` / `3,287.9 tok/s` | **`144.2`** / `3,123.5 tok/s` | `+4.3%` (`+2.2%` full logits) | `553.6` → **`427.0 ms`** | `1,304` → **`1,034 MiB`** | Exact hash |
| `Q4_0` / `F16` KV / `256p/64d` | Warm | `297.5` / `7,965.3 tok/s` | **`331.8`** / `7,013.7 tok/s` | `+11.5%` (`+5.4%` full logits) | `309.7` → **`208.5 ms`** | `676` → **`408 MiB`** | Exact hash |
| `Q4_K_M` / `F16` KV / `256p/64d` | Warm | `266.4` / `4,892.8 tok/s` | **`291.9`** / `4,448.9 tok/s` | `+9.5%` (`+4.3%` full logits) | `323.2` → **`222.2 ms`** | `718` → **`450 MiB`** | Exact hash |
| `Q4_K_M` / `Q8_0` KV (rot) / `256p/64d` | Warm | `256.7` / `4,608.1 tok/s` | **`280.6`** / `4,258.1 tok/s` | `+9.3%` | `322.6` → **`220.8 ms`** | `712` → **`444 MiB`** | Exact hash |
| `Q4_0` / `F16` KV / `2048p/64d` | Warm | `280.4` / `12,656.6 tok/s` | **`311.4`** / `12,175.7 tok/s` | `+11.0%` | `312.8` → **`207.8 ms`** | `684` → **`414 MiB`** | Exact hash |
| `Q4_K_M` / `F16` KV / `4096p/64d` | Warm | `242.6` / `10,910.0 tok/s` | **`264.4`** / `10,507.1 tok/s` | `+9.0%` | `324.2` → **`222.8 ms`** | `752` → **`482 MiB`** | Exact hash |
| `Q4_K_M` / `F16` KV / `256p/64d` | **Cold** | `254.0` / `3,307.5 tok/s` | **`263.6`** / `1,860.3 tok/s` | `+3.8%` | `1,493.7` → **`1,370.6 ms`** | `718` → **`450 MiB`** | Exact hash |

**Trade-offs:**
- **Prefill:** First-call warm prefill trails vanilla `1579b02` by `3.7%–11.9%` (`~4–14 ms` cuBLAS/VMM init; steady-state `Q4_0` `256p` is `13,868–14,146 tok/s`). Cold disk prefill trails due to lazy CPU `token_embd` mmap faulting, while combined cold `load + TTFT` is `4.0%` lower than vanilla `1579b02` (`1,508.2` vs. `1,571.1 ms`).
- **Peak VRAM (`~268 MiB` delta):** Vanilla reserves `n_outputs = n_ubatch = 512` logits (`305.77 MiB` on `151,936`-vocab Qwen2.5); Zwaan reserves `n_outputs = 1` (`34.01 MiB`, expanding on demand). Savings scale as `~(n_ubatch - 1) × n_vocab × 4 B` and are not a fixed constant across smaller-vocab models.
- **Full-logits copy:** Copying full `608 KiB` logits every token narrows decode delta to `+5.4%` (`Q4_0`: `312.4` vs. `296.4`), `+4.3%` (`Q4_K_M`: `275.5` vs. `264.0`), and `+2.2%` (`F16`: `140.6` vs. `137.5`).

### 2. MoE Native vs. Vanilla Upstream `llama.cpp 1579b02` (Tesla T4 SM 7.5, `v0.1.0-beta.6` Reference)

- **Hardware / Backend:** Colab Tesla T4 (`16 GB` VRAM, SM 7.5, `COLAB_INDEPENDENT_HW`, CUDA `13.0`), Linux `x86_64` — **not** RTX 3050 Ti SM 8.6.
- **Execution Config:** Warm `n=3` matched **medians**, `gen=64` (baseline engine `6915ff8` / `HEAD:engine = df2a0f8`).
- **Ledgers:** [`../releases/v0.1.0-beta.6.md`](../releases/v0.1.0-beta.6.md) · [`../measurements/z10f-colab-sm75/REPORT.md`](../measurements/z10f-colab-sm75/REPORT.md)

| Model / Quant | Context (`n_ctx/pp/gen`) | Zwaan Warm Median | `llama.cpp` `oo=0` | `llama.cpp` `oo=1` | Cold vs. Warm Parity |
| --- | --- | ---: | ---: | ---: | --- |
| `Gemma-4-26B Q4_0` | `512 / 64 / 64` | **`21.36 tok/s`** | `13.53 tok/s` | `14.24 tok/s` | `64/64` exact |
| `Gemma-4-26B Q4_0` | `2048 / 256 / 64` | **`20.86 tok/s`** | `12.80 tok/s` | `14.27 tok/s` | `64/64` exact |
| `Qwen4-35B-A3B UD-Q4_K_M` | `512 / 64 / 64` | `9.41 tok/s` | `14.52 tok/s` | `16.41 tok/s` | `fmm=6` |
| `Qwen4-35B-A3B UD-Q4_K_M` | `2048 / 256 / 64` | **`20.96 tok/s`** | `14.14 tok/s` | `16.08 tok/s` | `fmm=0` |
| `Qwen4-35B-A3B UD-Q4_K_M` | `8192 / 512 / 64` | **`18.78 tok/s`** | `14.49 tok/s` | `16.22 tok/s` | `64/64` exact |
| `Qwen4-35B-A3B UD-IQ3_XXS` | `512 / 64 / 64` | **`13.29 tok/s`** | `10.01 tok/s` | `10.23 tok/s` | `fmm=9` |
| `Qwen4-35B-A3B UD-IQ3_XXS` | `2048 / 256 / 64` | **`15.43 tok/s`** | `9.48 tok/s` | `10.62 tok/s` | `fmm=4` |
| `Qwen4-35B-A3B UD-IQ3_XXS` | `8192 / 512 / 64` | **`11.49 tok/s`** | `10.04 tok/s` | `10.03 tok/s` | `fmm=4` |
| `Qwen4-35B-A3B UD-Q4_K_XL` | `512 / 64 / 64` | `14.51 tok/s` | `14.22 tok/s` | `15.58 tok/s` | `fmm=3` |
| `Qwen4-35B-A3B UD-Q4_K_XL` | `2048 / 256 / 64` | **`21.16 tok/s`** | `14.39 tok/s` | `16.17 tok/s` | `fmm=0` |
| `Qwen4-35B-A3B UD-Q4_K_XL` | `8192 / 512 / 64` | **`20.15 tok/s`** | `14.33 tok/s` | `15.76 tok/s` | `64/64` exact |

### 3. Z10-B.6 Integrated Pure-Software Delta (RTX 3050 Ti SM 8.6)

Stage 4 matched A/B/A (`i5-11300H` + RTX 3050 Ti `4 GB`, `no_turbo=0`, Dynamic Boost `60–90 W`) showed parity-neutral, non-regressing behavior (`tok_eq=True`, `ΔVRAM=0.0 MiB`, `sw_d=0.0 MiB`). Ledgers: [`../measurements/z10b-validation/b6-integrated-final-report.md`](../measurements/z10b-validation/b6-integrated-final-report.md) and [`../measurements/z10b-baseline/power-profile-isolation.md`](../measurements/z10b-baseline/power-profile-isolation.md).

### 4. `v0.1.1-alpha.1` GLM Tier-B/C Single-Config Probe (Experimental, No Perf Claim)

- **Hardware / Model / Config:** Colab Tesla T4 (`sm_75`, CUDA `13.0.88`), `OLMoE-1B-7B-0924-Instruct-Q4_0`, `ngl=999`, `n_ctx=512`, `pp=16`, `gen=24`, `max_ec_slots=256`, `threads=4` (opt-in `enable_glm_elastic=true`).
- **Results:** `24/24` exact greedy parity across pre/during/post resize, `backing_allocations: 2 -> 1`, `EC -> KV = 2 MiB`, `KV -> EC = 864 MiB`, `6` mid-decode resizes (`p50=102 us`, `p95=215.25 us`, `p99=223.05 us`, `max=225 us`).
- **Trade-offs (disclosed, no optimization claimed):** `driver_vram_returned_bytes=0`, `peak_vram_mib` `1292.875 -> 1338.875 MiB` (`+46.0 MiB`, `+3.56%`), `committed_tok_s` `28.30 -> 25.39` (`-10.3%`), `ITL p99` `45.25 -> 170.34 ms`, `split_static_rebuilds` `1 -> 5`.
- **Ledger:** [`../research/zaef/14-r4-3-physical-gpu-validation-results.md`](../research/zaef/14-r4-3-physical-gpu-validation-results.md).

## Historical Results (Not Current Native Release Claims)

### Legacy Patched `llama.cpp` Reference Engine — P3 MoE Prefill (`g0-paired-verification.md`)

These results ran on the **historical patched `llama.cpp` reference adapter**, comparing **P3 OFF (batch-major) vs. P3 ON (layer-major)** on the same binary — **not** the zero-`libllama` native engine and **not** vanilla upstream `llama.cpp`. Ledger: [`../measurements/g0-correctness-and-safety/g0-paired-verification.md`](../measurements/g0-correctness-and-safety/g0-paired-verification.md).

| Model / Config (`4 GB` VRAM) | Cache | P3 OFF (Batch-Major) | P3 ON (Layer-Major) | Warm Decode | Peak VRAM | Parity |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Gemma-4-26B Q4_0`, `32K Q8_0 KV`, `7,466p` | Warm | `115.52 s` (`64.7 tok/s`) | **`10.44 s`** (`715.7 tok/s`, `11.07×`) | `19.76–20.97 tok/s` | `2,924 MiB` | `5/5` hash |
| `Qwen4-35B-A3B Q4_K_M`, `16K Q8_0 GPU KV`, `7,390p` | Warm | `59.17 s` (`125.0 tok/s`) | **`21.62 s`**\* (`342.0 tok/s`, `2.74×`) | `18.52–19.66 tok/s` | `3,594 MiB` | `7/7` hash |
| `Qwen4-35B-A3B Q4_K_M`, `16K Q8_0 GPU KV`, `7,390p` | **Cold** | `78.23 s` (`94.5 tok/s`) | **`42.23 s`** (`175.1 tok/s`, `1.85×`) | `21.10 tok/s` | `3,594 MiB` | Exact |

*\*`1/3` warm Qwen4 P3 trials hit a `35.62 s` outlier due to a `+445.9 MiB` desktop swap event.*

### Other Historical Sprint Reports & Contaminated Runs

- **Z5–Z8 native sprint reports:** [`z5-baseline-post-reboot/REPORT.md`](../measurements/z5-baseline-post-reboot/REPORT.md) · [`z6-final-report/REPORT.md`](../measurements/z6-final-report/REPORT.md) · [`z7-final-report/REPORT.md`](../measurements/z7-final-report/REPORT.md) · [`z8-validation-report/REPORT.md`](../measurements/z8-validation-report/REPORT.md)
- **Contaminated run (do not cite as baseline):** [`z5-baseline-2026-12-22-contaminated/CONTAMINATED.md`](../measurements/z5-baseline-2026-12-22-contaminated/CONTAMINATED.md)
- **Full immutable ledger index:** [`../measurements/README.md`](../measurements/README.md) · [`../guides/benchmarks-security-and-contributing.md`](../guides/benchmarks-security-and-contributing.md)
