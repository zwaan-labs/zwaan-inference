# Zwaan Inference — Z5 Performance Engineering Report (`2026-12-22`)

> **Branch:** `sprint/z5-adaptive-execution` (base: `origin/main` @ `6033b69` / `v0.1.0-beta.3`)
> **GGML substrate:** `1579b02545274244eb159d204218d8dfab37baf0` (unmodified; zero `libllama` / `libargus` in native builds)
> **Environment (post-reboot clean capture):** Linux `7.3.9-zen1-1-zen`, glibc `2.44`, GCC `16.2.1`, Intel Core i5-11300H (4C/8T, L3 `8 MiB`, AVX-512 VNNI/VBMI), `31 GiB` RAM (`19–23 GiB` free), `4.5 GiB` swap (`0B` idle), `RTX 3050 Ti Laptop GPU` (`3792 MiB` usable, SM `8.6`, Driver `620.85.02` == NVRM `620.85.02`, CUDA `13.5 V13.5.79`, PCIe Gen3 x4 current / x16 max), KIOXIA-EXCERIA SATA SSD (`btrfs`, `zstd`).
> **Contaminated capture quarantined:** Pre-reboot run overlapping a host package update is quarantined at [`../z5-baseline-2026-12-22-contaminated/`](../z5-baseline-2026-12-22-contaminated/CONTAMINATED.md) and **never** reused here.

---

## 1. Phase A — Technical Debt & Infrastructure Fixes

| Area | Commit | Outcome |
| --- | --- | --- |
| **A1 CUDA cache isolation (`#48`)** | `53e86fc` | Extracted `engine/cmake/ggml_substrate/platform/macos.cmake`; added `target_os` scoping, symlink fail-closed check, optional `patch_sha256`, and provenance validation in `tools/packaging/{cuda_substrate_cache,windows_cuda_cache}.py` + workflow negative path filters. `101/101` pytest PASS. |
| **A2 Native KV defaults (`#68`)** | `11dc50b` | Absent legacy `q4_0` default coerced to `f16` on native entrypoints (`effective_native_kv_cache_type()`, `KvDtype::parse_strict()`), explicit opt-in preserved (verified against host `~/.argus_runtime/config.json` vs isolated `ZWAAN_RUNTIME_DIR` returning `f16`). |
| **A3 Correctness debt (`#35`, `#36`)** | *(verified)* | `#35` `repro_ggml_fattn_row_offset`: reproduced on SM86 CUDA 13.5 (`FA` worst `1.330e-03`, `STD` `0..1.192e-07`); upstream `de66854` still unfixed. `#36` `repro_ggml_mmq_initcheck`: reproduced exact `18,540` initcheck errors (`nonfinite=0`); upstream `de66854` still unfixed. Both remain inherited GGML defects — no permanent substrate patch accumulated. |
| **A4 Release authorization policy** | `b144b22` | Documented split two-ruleset design in `GOVERNANCE.md` and `tools/github/config/rulesets.json` (`protect-release-tags-immutable` zero bypass + `protect-release-tags-creation` admin role 5). Live ruleset `29885886` intentionally left untouched pending maintainer approval. |

## 2. Phase B — Competitive Research & Decision Matrix (`#72`)

Full pinned source-level audit of FerrousLLM (`e0fa06ac`), `llama.cpp` (`de66854` / `1579b02`), `vllm` (`af29fcd`), `sglang` (`3129038`), and `flashinfer` (`7bfe2eb`): [`docs/research/z5-competitive-architecture-study.md`](../../research/z5-competitive-architecture-study.md).

FerrousLLM is Windows-only (`src/tiered.rs` Win32 `CreateFileW`/`VirtualAlloc`/`FILE_FLAG_NO_BUFFERING`) -> **`NOT_TESTED`** on Linux.

## 3. Phase C1 / C3 — Clean Post-Reboot Baselines & Interconnect Ceilings

### Measured Hardware Ceilings
- **PCIe Gen3 x4 (`128 MiB`, 8 iters):** `h2d_pinned = 3.13 GB/s`, `d2h_pinned = 3.29 GB/s`, `h2d_pageable = 3.09 GB/s`, `d2h_pageable = 2.84 GB/s` ([`pcie_bw.jsonl`](pcie_bw.jsonl)).
- **Host DDR Read Curve (`128 MiB` = `16× L3`, 3 passes/point, [`plan_gemma26.json`](plan_gemma26.json) / [`plan_olmoe.json`](plan_olmoe.json)):**
  - `1` thr: `17.62–20.01 GB/s` (explains the `#29` legacy `19.9 GB/s` scalar single-thread number)
  - `2` thr: `30.29 GB/s`
  - `4` thr: `36.05 GB/s` (`max 36.65`, optimal >=97% peak on physical cores)
  - `8` thr: `36.14–36.71 GB/s` (`max 37.21`, **`1.83×–2.05×`** over single-thread)

### Clean Native Baselines (`n_ctx=512`, `pp=64`, `gen=32`, `f16` KV, 3 trials unless noted)

| Model | SHA256 (prefix) | Mode | Prefill (`tok/s`) | TTFT (`ms`) | Decode (`tok/s`) | ITL p50 (`ms`) | VRAM Δ (`MiB`) | RSS (`MiB`) | H2D (`MiB`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-0.5b Q4_0` | `7671c0c3` | `cpu` | `249.5–303.9` | `211–257` | `57.1–64.2` | `14.9–16.0` | `0` | `772` | `0` |
| `qwen2.5-0.5b Q4_0` | `7671c0c3` | `gpu` | `5,898–8,653` | `7.4–10.9` | **`334.9–335.7`** | `2.96` | `374` | `507` | `0` |
| `qwen2.5-0.5b Q4_K_M` | `74a4da8c` | `cpu` | `27.9–112.7` | `568–2296` | `37.2–53.1` | `16.9–24.5` | `0` | `819` | `0` |
| `qwen2.5-0.5b Q4_K_M` | `74a4da8c` | `gpu` | `4,707–7,714` | `8.3–13.6` | **`291.0–291.9`** | `3.40` | `416` | `539` | `0` |
| `Qwen3.5-0.8B Q4_0` | `57d19977` | `cpu` | `25.5–46.3` | `1384–2506` | `13.5–14.5` | `65.3–69.9` | `0` | `1,028` | `0` |
| `Qwen3.5-0.8B Q4_0` | `57d19977` | `gpu` (pre-E1) | `1,058–1,143` | `56.0–60.5` | `20.3–20.4` | `49.3` | `588` | `548` | `0` |
| `OLMoE-1B-7B Q2_K` | `30a594dc` | `gpu` | `1,487–1,739` | `36.8–43.0` | **`199.6–204.6`** | `4.82` | `2,554` | `643` | `0` |
| `OLMoE-1B-7B Q2_K` | `30a594dc` | `moe-cpu` | `75.8–77.5` | `826–844` | `27.7–40.0` | `24.0–29.9` | `368` | `2,766` | `0` |
| `OLMoE-1B-7B Q2_K` | `30a594dc` | `moe-mixed` | `75.9–76.6` | `835–843` | `45.3–47.9` | `20.6–21.7` | `648` | `3,283` | `2,224` |
| `OLMoE-1B-7B Q2_K` | `30a594dc` | `moe-stream` | `43.1–77.3` | `828–1486` | `1.25–1.33` | `747–774` | `648` | `3,277` | `71,168` |
| `Gemma-4-E4B Q4_K_M` | `85a896a0` | `cpu` | `55.2–58.7` | `1091–1159` | `9.31–9.70` | `102–107` | `0` | `3,400` | `0` |
| `Gemma-4-E4B Q4_K_M` | `85a896a0` | `gpu` (`3072M`) | `1,297–1,404` | `45.6–49.3` | **`49.4–50.1`** | `19.9` | `2,996` | `831` | `0` |
| `Gemma-4-26B Q4_0` | `3eca3b8f` | `moe-cpu` | `15.2–15.5` | `4128–4217` | `20.1–21.3` | `47.1–48.9` | `1,938` | `12,637` | `0` |
| `Gemma-4-26B Q4_0` | `3eca3b8f` | `moe-mixed` | `11.9–13.0` | `4934–5397` | `13.3–20.8` | `48.2–72.5` | `2,758` | `14,166` | `12,251` |
| `Gemma-4-26B Q4_0` | `3eca3b8f` | `moe-stream` (`gen=4`) | `13.1–13.5` | `4752–4900` | `0.22–0.24` | `4126–4567` | `2,758` | `14,154` | `49,005` |
| `Qwen4-35B-A3B Q4_K_M` | `3541f3a4` | `moe-cpu` (`t0` cold, `gen=12`)* | `0.17` | `373,046` | `0.53` | `1,520` | `2,402` | `15,793` | `0` |

*\*`Qwen4-35B-A3B` (`29,305 MiB` cpu mmap = `17,280 MiB` routed experts + `12,025 MiB` PLE/embd/output) exceeds `19–20 GiB` free host RAM: `majflt = 4,123,078`, `swap_delta = +2,746.9 MiB`, `cpu_sys = 54.3 s` vs `cpu_user = 12.3 s`. Remaining trials halted after `t0` to avoid SATA SSD thrashing.*

### Matched Competitive Baseline vs `llama.cpp 1579b02` (`llama-server`, `pp=64`, `f16` KV, `t=4, tb=8`)

| Model / Config | `llama.cpp 1579b02` (`pp` / `dec`) | Zwaan Native (`pp` / `dec`) | Note |
| --- | ---: | ---: | --- |
| `qwen2.5-0.5b Q4_0` GPU | `7,008 / 274.6 tok/s` | **`7,841 / 335.2 tok/s`** | `+22.1%` decode (C++ harness vs HTTP server) |
| `OLMoE-1B-7B Q2_K` GPU | `1,696 / 194.4 tok/s` | **`1,630 / 203.1 tok/s`** | `+4.5%` decode |
| `Gemma-4-26B` `oo=0` (`pp=64`) | `36.0 / 19.56 tok/s` | **`40.0 / 20.28 tok/s`** | `+11%` prefill, `+3.7%` decode |
| `Gemma-4-26B` `oo=1` (`pp=64`) | `30.2 / 20.06 tok/s` | `15.5 / 20.31 tok/s` | Zwaan `oo=1` hurt by hidden H2D (`nsys`) |
| `Gemma-4-26B` `--moe-cache-mib 1024` | `33.1 / 21.56 tok/s` (`t0`) | **`59.0 / 22.16 tok/s`** (`E4 rp1`) | Zwaan `Q4_0_8x8` beats `moe-cache` on both |
| FerrousLLM (`e0fa06ac`) | `NOT_TESTED` | — | Windows-only Win32 tiered loader |

## 4. Phase C2 — Critical-Path Decomposition (`nsys` + Separate Routing Runs)

1. **`Qwen3.5-0.8B` GPU (`nsys_qwen35_08b_gpu.sqlite`):** GPU compute kernels totaled `~11 ms` across 16 steps while **`[CUDA memcpy Device-to-Host]` ran `1,248` transfers (`678.2 MB`, `206.8 ms`)** because `RecurrentStateStore::prepare_batch_write` copied all 18 recurrent layers' SSM+conv state D2H and hashed them on **every** token. On `Qwen4-35B-A3B` (`63.1 MiB` recurrent state), that alone consumed **`~20 ms/tok`** over PCIe Gen3 x4 out of a `25 ms/tok` target budget.
2. **`Gemma-4-26B` `moe-cpu` (`nsys_gemma26_moecpu.sqlite`):** `ggml_backend_sched_new(..., op_offload=true)` secretly issued **`26.5 GB` (`72.2 s`) of H2D `cudaMemcpy`** (`285 MB + 143 MB` × `29` layers × `2` prefills) during prefill! During decode, GPU traffic was negligible (`~4.7 ms` total D2H = `2.5 µs` avg); **`~88%` (`~42–45 ms/tok`)** was CPU `ggml_mul_mat_id` reading `765.7 MiB/tok` (`~18.2 GB/s` ≈ `50%` of `36.7 GB/s` DDR peak).
3. **Routing Skew (separate `--profile-routing` runs, zero timing distortion):**
   - `OLMoE-1B-7B` (`E=64, k=8`): `avg_uniq/ev = 9.6`, `top10pct_mass = 21.2%`, **`prev_step_reuse = 43.8%`**.
   - `Gemma-4-26B` (`E=128, k=8`): `avg_uniq/ev = 11.6`, `top10pct_mass = 29.0%`, **`prev_step_reuse = 59.9%`**.
4. **35B-class `40 tok/s` (`25 ms/tok`) Bandwidth Reality Check:**
   - `Qwen4-35B-A3B` active experts/token = `540 MiB` (`566.2 MB`).
   - PCIe Gen3 x4 (`3.13 GB/s`): **`180.7 ms/tok`** (`5.5 tok/s` hard ceiling if streamed uncached).
   - Host DDR peak (`36.7 GB/s`): **`15.4 ms/tok`** (`64.8 tok/s` theoretical ceiling **only** if all `17.28 GiB` experts stay RAM-resident with zero paging).
   - Current box (`19–20 GiB` free RAM vs `29.3 GiB` mmap on SATA SSD): **`StorageIoBound`**, physically infeasible to reach `40 tok/s` without `48–64 GiB` RAM (or eliminating `11.5 GiB` PLE pressure).

## 5. Phase D — Z5 Adaptive Execution Planner (`#29`)

- Added [`rust/crates/zwaan-core/src/hw_discovery/bandwidth.rs`](../../../rust/crates/zwaan-core/src/hw_discovery/bandwidth.rs) (L3-exceeding multi-threaded DDR sweep, optimal thread count at `>=97%` peak, zero D3cold wake; reused by `tuner/candidates.rs`).
- Added [`rust/crates/zwaan-core/src/planner/adaptive.rs`](../../../rust/crates/zwaan-core/src/planner/adaptive.rs), [`adaptive_cost.rs`](../../../rust/crates/zwaan-core/src/planner/adaptive_cost.rs), and [`adaptive_tests.rs`](../../../rust/crates/zwaan-core/src/planner/adaptive_tests.rs) (all < 800 lines): checked-arithmetic resource model, 6 strategies, explicit rejection reasons, overlap-safe cost model, zero silent context/quant/backend downgrades, CLI exposed via `zwaan plan --adaptive [--probe-ddr] [--pcie-h2d-gbs] [--target-decode-tok-s]`.
- Live hardware calibration caught & fixed 3 bugs: `cpu_rem` accounting, `FullGpuResident` priority over 100%-pinned `hybrid_hot_cache` (`OLMoE`), and including `ple_bytes` in cold-storage penalty (`Qwen4-35B-A3B` now accurately predicts `StorageIoBound`, `storage_ms=669.4 ms`, `1.37 tok/s` vs measured `0.53 tok/s`).

## 6. Phase E — Optimization Experiments (Before / After)

| Exp | Lever | Hypothesis | Result (3-round A/B medians) | Parity / Safety | Decision |
| --- | --- | --- | --- | --- | --- |
| **E1** | `ZWAAN_RECR_D2D_BACKUP` (default ON) | Replace per-step D2H recurrent tx backups with GPU D2D shadow rows | **`Qwen3.5-0.8B`:** pp `1,161.6 → 4,691.4 tok/s` (**`4.04×`**), dec `20.82 → 168.56 tok/s` (**`8.10×`**, p50 `48.02 → 5.91 ms`), VRAM `+20 MiB`, RSS `-20 MiB` | `32/32` bit-exact (3/3), `memcheck` `0 errors`, `z4_hybrid --gpu` `626/626` | **ACCEPTED** |
| **E2** | `ZWAAN_SCHED_OP_OFFLOAD=0` (env gate) | Stop `ggml_backend_sched` secretly copying `26.5 GB` H2D on `moe-cpu` short prefills | `Gemma-4-26B pp=64`: pp `15.5 → 40.0 tok/s` (`2.6×`), `-206 MiB` VRAM, **`-5.0 GiB` RSS**; `OLMoE pp=64`: `85.6 → 162.1 tok/s` (`1.89×`); crossover **`pp ≈ 175`** (`pp=256`: `oo=1 60.9` vs `oo=0 41.7`) | `Gemma-4-26B` `32/32` bit-exact; `OLMoE` diff `3/32` (Q2_K GPU/CPU FP near-tie) | **CONDITIONAL** (env gate kept; automate via `pp` threshold in Z6) |
| **E3** | Thread sweep `2/4/6/8` (`Gemma-4-26B`, `oo=0`) | Physical cores avoid SMT thrashing | `t=2`: `14.8`, **`t=4`: `19.0–19.6`**, `t=6`: `10.4–15.0`, `t=8`: `3.1–20.4` (`612 ms` p95) | `17/17` `pp=64` bit-exact | **VALIDATED** (`bandwidth.rs` optimal=4) |
| **E4** | `ZWAAN_CPU_REPACK=1` (opt-in, RAM guard) | Repack CPU `*_exps` into `CPU_REPACK` (`q4_0_8x8`) | `Gemma-4-26B Q4_0 pp=64`: pp `38.4 → 59.0` (`+54%`), dec `20.27 → 22.16` (`+9.3%`, load `33–45s`, RSS `13.9–16.8 GiB`); `pp=256`: pp `34.6 → 59.6` (`+72%`), dec `13.86 → 22.62` (`+63%`). **`OLMoE Q2_K`:** dec `51.52 → 48.78` (`-5.3%`), RSS `+69%` | `Gemma26 pp64` `32/32` bit-exact; `pp256` near-tie matched `llama.cpp 1579b02` (`token 100` / `67406`) | **CONDITIONAL** (`Q4_0`/`Q4_K` opt-in only); **`Q2_K` REJECTED & removed** |

## 7. Validation, Sanitizers & Coverage Status

| Check | Result |
| --- | --- |
| `cargo clippy --workspace --all-targets -- -D warnings` | PASS |
| `cargo test --workspace` + `cargo build --release --bin zwaan` | PASS (all crates; `zwaan-core` `43/43`, `zwaan-cli` `11/11`, `z3_scheduler_suite` `9/9`, `zwaand` suites PASS) |
| `pytest` (cache, CI, macOS pkg, Colab, Python SDK, import hygiene, PR policy) | **`101 passed`** |
| C99 ABI (`test_zwaan_c99_abi`, symbol count, zero `libllama`/`libargus`) | PASS (`47` symbols) |
| `test_zwaan_z4_hybrid --gpu` (E1 D2D shadow backup on SM86) | **`626 PASS, 0 FAIL`** (`0.000e+00` matched-shape, `2.231e-05` prefix sweep) |
| `test_zwaan_z43_moe_qsa --only-qsa --only-olmoe` (SM86) | **`46 PASS, 0 FAIL`** |
| `compute-sanitizer --tool memcheck` (`Qwen3.5-0.8B` E1 D2D + `z43_moe_qsa`) | **`0 errors`** |
| `ASan + UBSan` (`test_zwaan_z4_hybrid`, pure CPU) | **`314 PASS, 0 FAIL`** (zero sanitizer errors) |
| `compute-sanitizer --tool initcheck` (`#36` inherited MMQ) | Reproduced known `18,540` upstream errors (`nonfinite=0`) |
| Windows SM75/80/89, macOS Metal, L4/A100/Blackwell, ROCm, ARM64, Colab T4, FerrousLLM | **`NOT_TESTED`** (no physical HW / session invoked this run) |

## 8. Recommended Z6 Sequence & Proposed Next Version

1. **Automated `op_offload` crossover in `Qwen2Runner`** (`pp < ~175` -> `op_offload=false` on `moe-cpu`, saving `5 GiB` RSS & `2.6×` TTFT on short prompts while keeping GPU `mul_mat_q` for long prefills).
2. **Tier-0 per-expert VRAM hot cache (`engine/src/zwaan_expert_cache.{h,cpp}`)** using the `1.7–2.0 GiB` idle VRAM left by `Gemma-4-26B moe-cpu` (exploiting measured `59.9%` `prev_step_reuse` / `29.0%` `top10pct_mass` with hysteresis admission, no edits to `zwaan_moe_streamer.cpp`).
3. **Parallelize `CPU_REPACK` initialization** to reduce `Gemma-4-26B` load time from `33–54 s` to `<8 s`, plus evaluate `ZWAAN_CPU_REPACK=1` on `Qwen4-35B-A3B` (`Q4_K`) on `48–64 GiB` RAM hardware.
4. **Eliminate per-layer `ggml_cgraph` rebuild/reset/alloc/sync + `h_cur` D2H/H2D round-trips** in `zwaan_qwen2_layer_major.cpp` and hoist `pkv_.seq_block_slots` outside the token loop.
5. **Dynamic-shape CUDA Graphs (`#34`) & `GGML` `fattn`/`mmq` upstream tracking (`#35`, `#36`)**.

**Proposed next version (NOT bumped or published):** **`v0.1.0-beta.4`** (Z5 adaptive planner, E1 `8.1×` hybrid speedup, opt-in E2/E4 MoE levers, `#68` native KV default fix, A1 CUDA cache isolation, A4 release policy, `#72` competitive study).
