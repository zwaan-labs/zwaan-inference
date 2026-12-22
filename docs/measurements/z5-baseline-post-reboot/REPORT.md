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
| **E4** | `ZWAAN_CPU_REPACK=1` (opt-in, RAM guard) | Repack CPU `*_exps` into `CPU_REPACK` (`q4_0_8x8`) | `Gemma-4-26B Q4_0 pp=64`: pp `38.4 → 59.0` (`+54%`), dec `20.27 → 22.16` (`+9.3%`, load `33–45s`, RSS `13.9–16.8 GiB`); `pp=256`: pp `34.6 → 59.6` (`+72%`), dec `13.86 → 22.62` (`+63%`). **`OLMoE Q2_K`:** dec `51.52 → 48.78` (`-5.3%`), RSS `+69%` | `Gemma26 pp64` `32/32` bit-exact; `pp256` see §9–§11 (`MOE_ROUTER_CASCADE` hypothesis, not proof of zero defect) | **CONDITIONAL** (`Q4_0`/`Q4_K` opt-in only); **`Q2_K` REJECTED & disabled** |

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
3. **Parallelize `CPU_REPACK` initialization** to reduce `Gemma-4-26B` load time from `33–54 s` to `<8 s`, plus evaluate `ZWAAN_CPU_REPACK=1` on `Qwen4-35B-A3B` (`Q4_K`) on `48–64 GiB` RAM hardware. *(Duplicate residency / `mmap` page reclamation / memory accounting moved to **Z5.2**; see §11.)*
4. **Eliminate per-layer `ggml_cgraph` rebuild/reset/alloc/sync + `h_cur` D2H/H2D round-trips** in `zwaan_qwen2_layer_major.cpp` and hoist `pkv_.seq_block_slots` outside the token loop.
5. **Dynamic-shape CUDA Graphs (`#34`) & `GGML` `fattn`/`mmq` upstream tracking (`#35`, `#36`)**.

**Proposed next version (NOT bumped or published):** **`v0.1.0-beta.4`** (Z5 adaptive planner, E1 `8.1×` hybrid speedup, opt-in E2/E4 MoE levers, `#68` native KV default fix, A1 CUDA cache isolation, A4 release policy, `#72` competitive study).

---

## 9. Phase A Independent Final Audit Corrections Addendum (`2026-12-22`)

Independent code & empirical audit of Draft PR `#74` (`eddd204`) identified and corrected the following items without modifying raw historical `.jsonl` logs:

1. **Adaptive planner honesty (`adaptive.rs`, `adaptive_cost.rs`):**
   - `plan_gemma26.json`, `plan_olmoe.json`, and `plan_qwen4.json` checked in above are **pre-fix snapshots** (they used host `kv_type="q4_0"` and selected `native_moe_hybrid_hot_cache`, which is NOT implemented in `engine/`; `plan_qwen4.json` also predated the `ple_bytes` storage-penalty fix).
   - Fixed code adds `ImplementationStatus` (`EstimatedUnimplemented` prevents `native_moe_hybrid_hot_cache` from becoming an executable plan), accounts for E1 `recurrent_shadow_bytes`, `qsa_kpool_bytes` in `partial_gpu_offload`, `ple_bytes`/`cpu_rem` in `native_moe_cpu_experts`, fail-closed `ram_available_bytes == 0`, discloses opt-in `cpu_repack_temp_bytes`, and uses `partially_calibrated_analytical` while VRAM/storage BW remain unmeasured constants.
2. **Gemma-4-26B `pp=256` divergence reclassification (`NEAR_TIE_CANDIDATE`, NOT resolved as harmless):**
   - Section 6 (`E4`) previously stated `pp256 near-tie matched llama.cpp 1579b02`. Independent matched comparison (`n_ctx=512`, `n_pp=256`, `f16` KV, `t=4/tb=8`, `fa=1`, `prompt_fnv1a=d0b724e310b5dad6`) between `ZWAAN_SCHED_OP_OFFLOAD=1` (`oo=1`) and `oo=0` shows **step-0 divergence**:
     - `oo=1`: `argmax=237044` (`18.267834`), `#2=100` (`18.065247`), `#3=67406` (`17.610207`), margin `0.202587`, free-run `[237044,100,100,45518,107,101,107,1]`.
     - `oo=0`: `argmax=67406` (`17.051268`), `#2=100` (`16.747210`), `#3=236772` (`16.259907`), margin `0.304058`, free-run `[67406,243371,24755,24852,67406,243371,24755,24852]`.
     - Full 262,144-logit diff at `step=0`: `max_abs=9.710e+00`, `rms=1.876e+00`, `rel_l2=4.131e-01`, `cos=0.91129541` (`tok 237044` delta `+3.160`, `tok 16493` delta `-4.938`).
     - Intermediate tensors: `attn_out-0` is bit-exact (`max_abs=0.000e+00`, `cos=1.00000000`); drift begins at `l_out-0` (`max_abs=3.558e-02`, `rms=7.511e-04`, `cos=0.99999987`, first offloaded GPU vs CPU `MUL_MAT_ID` MoE FFN), jumps at `l_out-1` (`max_abs=1.265e+00`), and compounds to `result_norm` (`cos=0.91682797`).
     - Teacher-forced `oo=0` on `oo=1`'s token history `[237044,100,100,45518,107,101,107]` matches steps `1, 3–7` and diverges at step `2` (`45518` vs `100`, where `oo=1` had `margin=0.012667`).
     - **Classification:** `NEAR_TIE_CANDIDATE` (pending full pure-CPU oracle / `ffn_moe_topk` layer-0..1 attribution; do NOT dismiss solely from `llama.cpp` divergence under a different config). `E4 (rp=1)` live `pp=256` logit dump is **`NOT_TESTED`** in this audit pass due to exhausted host swap (`4.5 GiB / 4.5 GiB`).
3. **E1 & E4 hardening + telemetry caveats:**
   - Added GPU sync barriers (`sync_gpu_locked()`) before host reads/writes/clears/destruction/migration, `tier_epoch_` stale-plan rejection across migration, GPU shadow OOM fallback to host backups, multi-chunk hybrid cancel rollback fix (`!skip_tx_backups`), checked `CPU_REPACK` arithmetic + cgroup v2 `effective_available_bytes()` + fail-closed `eff_avail == 0` + `swap_crit` fix for fresh processes + surgical mmap fallback.
   - `exp_e1..e4.jsonl` record empty `"sha256":""` (file hashes recorded in `z5-checkpoint-2026-12-22.md`).
   - `exp_e4_cpu_repack.jsonl` misattributed `CPU_REPACK` host tensors to `exp_gpu_mib` (`12,251.2 MiB`) because `ggml` `CPU_REPACK` leaves `iface.is_host == nullptr`; fixed in `zwaan_moe_streamer.cpp`.
   - `z5_native_bench.cpp` now emits `tx_backup_mib` alongside `recr_mib` (previously omitted E1 `+20 MiB` shadow VRAM).
   - `llamacpp_1579b02_matched.jsonl` compares Zwaan's C++ harness against `llama-server` HTTP endpoints across all rows (not matched measurement boundary).
   - Local measurements ran on **CUDA `13.5` / driver `620.85.02`** (local `libggml-cpu.so.1` linked with `libgomp`); release packages target **CUDA `12.8` / `-DGGML_OPENMP=OFF`** and are validated separately by CI.

---

## 10. Phase A Hardening Closure Addendum (`2026-12-22`)

1. **Linux CUDA cache strict provenance enforcement (`cuda_substrate_cache.py`):**
   - Wired `--require-provenance` into all `verify` steps across `cuda-substrate-cache.yml`, `publish-pypi.yml` (including newly added post-`manifest` verify), and `validate-cuda-substrate-cache.yml`.
   - Post-build verification additionally enforces exact `--expected-source-ref`, `--expected-source-sha`, `--expected-run-id`, `--expected-workflow`, and `--expected-event-name`.
   - `_validate_provenance()` rejects missing fields, non-40-hex `source_sha`, non-positive-int `run_id`, malformed/future `built_at_utc`, stale age (`--max-provenance-age-days`), control chars, and mismatches. Negative regression tests added in `tests/test_cuda_substrate_cache.py`.
2. **Gemma-4-26B `pp=256` divergence hypothesis — `MOE_ROUTER_CASCADE` (updated in §11):**
   - **Zwaan native CPU (`ngl=0`) vs upstream `llama.cpp 1579b02` CPU (`ngl=0`)** across all 262,144 logits (`prompt_fnv1a=d0b724e310b5dad6`, `n_ctx=512`, `f16` KV, `t=4/tb=8`, `fa=1`): **`max=0.000e+00`, `rms=0.000e+00`, `rel=0.000e+00`, `cos=1.00000000`, `argmax=100 == 100`**.
   - **Before vs after `0f38e10`** (no observer): `max_abs=0.0` (`237044 == 237044`). **Repeat determinism** with observer: `oo=1` `0.000e+00` (`11323`), `oo=0` `0.000e+00` (`67406`). Observing `ffn_moe_down-0` via `eval_callback` disables fusion and perturbs `L00` by `1.14e-05` (`oo=1`) / `7.63e-06` (`oo=0`), which cascades to `15.79` (`oo=1`) / `6.97` (`oo=0`) at `result_output`.
   - **Contiguous `ffn_moe_probs-*` (`[256, 128]`) exact top-8 routing attribution** (note: `ffn_moe_topk-*` is a non-contiguous `GGML_OP_VIEW` of `ggml_argsort_top_k`):
     - `L00` (`oo=1` vs `oo=0`): `ffn_moe_probs-0` exact (`max_dp=0.000e+00`, `0/256` flipped); first diff is `ffn_moe_down-0` (`dev=GPU` vs `dev=CPU` `MUL_MAT_ID`, `max=7.26e-03`).
     - `L00` (`oo=1` vs pure-CPU): `max_dp=8.69e-04`, flipping `1/256` token (`top8 - top9` gap **`0.000003`**).
     - `L01` (`oo=1` vs `oo=0`): `max_dp=1.48e-03`, flipping `7/256` tokens (gaps **`0.000002`–`0.000106`**, median `0.000039`).
     - `L02` (`oo=1` vs `oo=0`): `max_dp=3.45e-03`, flipping `24/256` tokens (gaps **`0.000004`–`0.000269`**, median `0.000091`).
   - Result: `oo=0` vs pure-CPU (`max=12.38`, `cos=0.6572`, `argmax=67406 vs 100`) diverges even further than `oo=1` vs pure-CPU (`max=7.32`, `cos=0.9449`, `argmax=11323 vs 100`). **`MOE_ROUTER_CASCADE` (30-layer discrete top-8 MoE amplification of `q4_0` GPU-vs-CPU kernel rounding) is the current evidence-supported hypothesis — NOT conclusive proof that Zwaan has no numerical defect.** Further hybrid-to-CPU oracle investigation is tracked in **Z5.2**.
3. **Recurrent migration scope mismatch fixed (`zwaan_paged_kv_migrate.cpp`, `zwaan_qwen2_lifecycle_seq.cpp`, `zwaan_qwen2_eval.cpp`):**
   - `PagedKvCache::migrate_seq` now rolls back moved blocks on synchronous partial failure.
   - `Qwen2Runner::kv_migrate_seq` rejects single-seq hybrid migration with `ExecStatus::Unsupported` (before mutating `pkv_` or `recr_`) if another active sequence holds KV blocks on a different tier, snapshots/restores exact per-block tiers on `recr_.migrate_all_tier` failure, and `eval_ubatch` auto-promotes `recr_` when a Host-migrated hybrid sequence resumes on a GPU runner.
   - Multi-sequence regression test (`test_hybrid_multiseq_migration_scope`) passes: `test_zwaan_z4_hybrid --gpu` **`690 PASS, 0 FAIL`**.
4. **CUDA Graph update error `910` analysis (`Qwen3.5-0.8B`, `n_ctx=512, pp=256, gen=64, 3 trials`):**
   - Default CUDA Graphs **ON**: decode **`168.26–169.34 tok/s`** (`itl_p50=5.88–5.93 ms`), `compute-sanitizer --tool memcheck` **`0 errors`** (zero error `910` retries during steady-state decode; `CUDA Graph id 6 reused`).
   - `GGML_CUDA_DISABLE_GRAPHS=1`: decode **`155.45–156.04 tok/s`** (`itl_p50=6.39–6.42 ms`, **`-7.9%` to `-8.1%`**, `+0.50 ms/tok`).
   - The 3 error `910` events in `test_zwaan_z4_hybrid --gpu` are confirmed recoverable upstream `libggml-cuda.so.1` re-instantiations (`ggml_cuda_graph_update_executable` at `ggml-cuda.cu:3296-3306` logs `CUDA graph update failed`, clears `cudaGetLastError()`, destroys old `cudaGraphExec_t`, and calls `cudaGraphInstantiate`) triggered by multi-dim memcpy nodes across shape changes (tracked in `#34`). CUDA Graphs remain **enabled by default**.
5. **Standalone C++ test dependency tracking fixed (`engine/CMakeLists.txt`, `tests/cpp/CMakeLists.txt`):**
   - Added opt-in `-DZWAAN_BUILD_TESTS=ON` targets (`test_zwaan_z4_hybrid`, `test_zwaan_z43_moe_qsa`, `test_zwaan_z4_hetero_kv`, `test_zwaan_z4_architectures`, `test_zwaan_c99_abi`, `z5_native_bench`) with automatic Ninja `-MD -MF` header tracking (`touch zwaan_recurrent_state.h` + `ninja -n` schedules rebuild of all 3 shared libraries + all 5 C++ executables).
6. **Memory pressure & E4 live validation (`NOT_TESTED` pending controlled reboot):**
   - Host swap remains **`4.5 GiB / 4.5 GiB` (`576 KiB` free)** with `19 GiB` available RAM. Repack was **not** forced.
   - Safe fail-closed check (`ZWAAN_CPU_REPACK=1` on `Gemma-4-26B`): `pressure_level() != ZWAAN_PRESSURE_NORMAL` refused repack cleanly (`exp_gpu_mib=0`, `exp_mmap_mib=12251.3`, `swap_delta_mib=-0.06`). Live `rp=1 pp=256` validation remains **`NOT_TESTED`** until swap pressure clears via controlled reboot.
7. **Post-audit planner artifacts & verified model SHA-256 provenance:**
   - Fresh post-audit snapshots (isolated `ZWAAN_RUNTIME_DIR`, `f16` default, `--pcie-h2d-gbs 3.13`, `partially_calibrated_analytical`):
     - `plan_olmoe_post_audit.json` (`n_ctx=2048`): `full_gpu_resident` (`vram_bandwidth_bound`, `3.83 ms/tok`)
     - `plan_gemma26_post_audit.json` (`n_ctx=4096`): `native_moe_cpu_experts` (`ddr_bandwidth_bound`, `32.84 ms/tok`)
     - `plan_qwen4_post_audit.json` (`n_ctx=4096`): `cpu_only` (`storage_io_bound`, `2730.64 ms/tok`)
   - Pre-fix `plan_*.json` and all historical raw `.jsonl` logs remain preserved verbatim (historical `exp_e1..e4.jsonl` carry empty `"sha256":""`).
   - Verified model SHA-256 provenance (recorded in `post_audit_provenance.json`):
     - `Qwen3.5-0.8B-Q4_0.gguf`: `57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf`
     - `olmoe-1b-7b-0924-instruct-q2_k.gguf`: `30a594dcb82aedfa10af714cdd218717dc00de71b980e7bf35d18055f82ea525`
     - `gemma-4-26B_q4_0-it.gguf`: `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d`
     - `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`: `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c`
     - `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf`: `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634`
     - `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf`: `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7`

---

## 11. Post-Reboot E4 `Gemma-4-26B pp=256` Validation & Correctness Addendum (`2026-12-22`)

Following the controlled reboot that cleared host swap pressure (`26–28 GiB` available RAM, `1.6 MiB / 4.5 GiB` swap used pre-bench, `zram0` `1.6M/4G`, `/swap/swapfile` `0B/512M`, RTX 3050 Ti `42.91°C` idle, driver == NVRM `620.85.02`, CUDA `13.5 V13.5.79`, `NO_STRAY_PROCS`), the previously blocked E4 live `Gemma-4-26B pp=256` ABBA and logit diagnostics were executed against `244412c`. Raw benchmark JSONL is preserved at [`e4_post_reboot_pp256.jsonl`](e4_post_reboot_pp256.jsonl) (binary `.bin` logit dumps and `.nsys-rep`/`.sqlite` profiler files are intentionally excluded from git).

- **Local CUDA scope disclosure:** Local validation ran on **CUDA `13.5 V13.5.79` / driver `620.85.02`** (local `libggml-cpu.so.1` linked with `libgomp`), NOT CUDA `12.8` / `-DGGML_OPENMP=OFF` release packages.
- **Model SHA-256:** `gemma-4-26B_q4_0-it.gguf` = `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d`.

### Methodology & Exact Commands

Four arms (`oo=0/1 × rp=0/1`), 3 trials per arm, `mode=moe-cpu`, `ngl=99`, `ctx=512`, `pp=256`, `gen=16`, `threads=4`, `threads-batch=8`, `kv=f16`, `fa=1` (all 12 rows carry `"sha256"`):

```bash
BD="<workspace>/scratch/llama.cpp-v240/build-cuda/bin"
MODEL="scratch/models/gemma-4-26B_q4_0-it.gguf"
SHA="3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d"
BENCH="scratch/wt-zwaan-z5/build-native-cuda/z5_native_bench"
OUT="docs/measurements/z5-baseline-post-reboot/e4_post_reboot_pp256.jsonl"
export ZWAAN_BACKEND_DIR="$BD"
export LD_LIBRARY_PATH="scratch/wt-zwaan-z5/build-native-cuda/out:$BD:/opt/cuda/lib64"

# Benchmark arms (repeat for oo=0,rp=0; oo=0,rp=1; oo=1,rp=1; oo=1,rp=0):
ZWAAN_SCHED_OP_OFFLOAD=<0|1> ZWAAN_CPU_REPACK=<0|1> "$BENCH" \
  --model "$MODEL" --mode moe-cpu --ngl 99 --ctx 512 --pp 256 --gen 16 \
  --threads 4 --threads-batch 8 --kv f16 --trials 3 --sha256 "$SHA" \
  --tag "pr_oo<0|1>_rp<0|1>" --json-out "$OUT"

# 262,144-logit free-run & teacher-forced diagnostics (prompt_fnv1a=d0b724e310b5dad6):
ZWAAN_SCHED_OP_OFFLOAD=0 ZWAAN_CPU_REPACK=1 gemma26_pp256_diag "$MODEL" "$SCR/g26_oo0_rp1_pr" 8
ZWAAN_SCHED_OP_OFFLOAD=0 ZWAAN_CPU_REPACK=1 gemma26_pp256_diag "$MODEL" "$SCR/g26_oo0_rp1_tf_oo0" 8 "67406,243371,24755,24852,67406,243371,24755"
ZWAAN_SCHED_OP_OFFLOAD=1 ZWAAN_CPU_REPACK=1 gemma26_pp256_diag "$MODEL" "$SCR/g26_oo1_rp1_pr" 8
ZWAAN_SCHED_OP_OFFLOAD=1 ZWAAN_CPU_REPACK=1 gemma26_pp256_diag "$MODEL" "$SCR/g26_oo1_rp1_tf_oo1" 8 "237044,100,100,45518,107,101,107"
```

### ABBA Throughput & Resource Measurements (`e4_post_reboot_pp256.jsonl`)

Across all 12 rows: `non_exp_gpu_mib=1504.09`, `exp_gpu_mib=0`, `exp_mmap_mib=12251.3`, `majflt=0`, `repack:` lines printed = `60` (30 layers × `gate_up` + `down`) in both `rp=1` arms.

| Arm | `load_ms` | `pp` med (`min..max`, CV*) | `dec` med (`min..max`, CV*) | `cpu_mmap` (MiB) | `rss` / `hwm` (MiB) | `vram_d` / `ws_gpu` (MiB) | `swp_d` (MiB) | `gen[0..7]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `pr_oo0_rp0` | `5855.8` | `47.30` (`47.06..47.92`, `0.8%`) | `20.32` (`20.15..20.48`, `0.7%`) | `12251.3` | `8370.1–8379.2` / `8379.2` | `1732` / `113.008` | `0.00` | `[67406,243371,24755,24852,67406,243371,24755,24852]` |
| `pr_oo0_rp1` | `15132.3` | **`67.40`** (`67.25..67.77`, `0.3%`) | **`22.59`** (`21.82..24.13`, `4.2%`) | `0.0146` | `24448.4–24457.6` / `26300.7` | `1732` / `113.008` | `-0.01..+0.16` | `[100,236771,236772,236770,236772,236770,236772,236770]` |
| `pr_oo1_rp1` | `7274.1` | `66.24` (`64.01..66.97`, `1.9%`) | `22.08` (`21.06..22.14`, `2.3%`) | `0.0146` | `25235.1–25244.2` / `26437.9` | `1732` / `113.008` | `-82.80..+1.29` | `[100,236771,236772,236770,236772,236770,236772,236770]` |
| `pr_oo1_rp0` | `619.3` | `61.14` (`61.10..61.16`, `0.0%`) | `20.74` (`20.63..21.28`, `1.4%`) | `12251.3` | `12635.2–12637.1` / `12637.1` | `1938` / `319.258` | `-3.50..-0.18` | `[237044,100,100,45518,107,101,107,1]` |

*\*Population CV (`pstdev / mean`).* Host temperature moved `42.44°C → 49.84°C → 52.56°C → 55.38°C → 59.66°C` (`58.03°C` post-diag); host swap moved `1.6 MiB → 1.6 MiB → 27 MiB → 206 MiB → 170 MiB` (`768 MiB` post-diag; `28 GiB` RAM available).

- **Measured delta (`pr_oo0_rp1`):** `+42.5%` prefill / `+11.2%` decode vs `pr_oo0_rp0`; `+10.2%` prefill / `+8.9%` decode and `-206 MiB` VRAM (`1938 → 1732 MiB`) vs `pr_oo1_rp0`. `exp_gpu_mib=0` confirms `CPU_REPACK` tensors stay off GPU.
- **Duplicate residency & memory accounting finding (moved to Z5.2):** When host RAM is plentiful, clean `mmap` page cache (`~12.25 GiB`) stays resident alongside anonymous `CPU_REPACK` buffers (`~12.25 GiB`), raising RSS to **`24.4–25.2 GiB`** and HWM to **`26.3–26.4 GiB`** (`~2×` expert bytes, vs `15.2 / 18.1 GiB` pre-reboot under eviction pressure), while `cpu_mmap_mib=0.0146` reflects repack buffer reclassification and `exp_mmap_mib=12251.3` retains the logical expert size. Investigation of `mmap` page reclamation, `madvise` safety, peak RSS, swap pressure, and planner resource-budget accuracy is tracked in **Z5.2** (not modified in `v0.1.0-beta.4`).

### Full 262,144-Logit & Teacher-Forced Parity (`prompt_fnv1a=d0b724e310b5dad6`)

| Comparison | `max` | `rms` | `rel` | `cos` | Argmax (top-1, margin) |
| --- | ---: | ---: | ---: | ---: | --- |
| `oo0_rp1` vs `oo1_rp1` (all 8 steps `0..7`) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.99999988..1.00000012` | Identical `[100,236771,236772,236770,236772,236770,236772,236770]` |
| `rc_cpu` vs `lo_cpu` (`llama.cpp 1579b02` CPU oracle, step 0) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.00000000` | `100` (`17.513`, `m=0.048`) == `100` (`17.513`, `m=0.048`) |
| `oo0_rp1` vs `oo0_rp0` (step 0) | `8.091e+00` | `1.520e+00` | `3.545e-01` | `0.94111615` | `100` (`17.919`, `m=1.004`) vs `67406` (`17.051`, `m=0.304`) |
| `oo1_rp1` vs `oo1_rp0` (step 0) | `8.569e+00` | `1.589e+00` | `3.499e-01` | `0.93822378` | `100` (`17.919`, `m=1.004`) vs `237044` (`18.268`, `m=0.203`) |
| `oo0_rp1` vs `lo_cpu` oracle (step 0) | `1.303e+01` | `3.455e+00` | `7.857e-01` | `0.69801897` | `100` (`17.919`, `m=1.004`) vs `100` (`17.513`, `m=0.048`) |
| `oo0_rp0` vs `lo_cpu` oracle (step 0) | `1.121e+01` | `3.175e+00` | `7.219e-01` | `0.73315388` | `67406` (`17.051`, `m=0.304`) vs `100` (`17.513`, `m=0.048`) |
| `oo1_rp0` vs `lo_cpu` oracle (step 0) | `1.456e+01` | `3.445e+00` | `7.834e-01` | `0.70339859` | `237044` (`18.268`, `m=0.203`) vs `100` (`17.513`, `m=0.048`) |

- **Teacher-forced `oo0_rp1` on `oo0_rp0` history `[67406,243371,24755,24852,67406,243371,24755]`:** `gen=[100,2933,24755,24852,67406,243371,24755,24852]` — matches **6/8** steps (`2–7`, `cos=0.84585351..0.98941487`); diverges at step 0 (`100` vs `67406`) and step 1 (`2933` `m=0.134` vs `243371` `m=0.230`).
- **Teacher-forced `oo1_rp1` on `oo1_rp0` history `[237044,100,100,45518,107,101,107]`:** `gen=[100,100,236771,45518,107,101,818,1]` — matches **5/8** steps (`1,3,4,5,7`, `cos=0.92365211..0.98251581`); diverges at step 0 (`100` vs `237044`), step 2 (`236771` vs `100` `m=0.013`), and step 6 (`818` `m=0.027` vs `107` `m=0.166`).
- **Epistemic classification (unchanged, NOT relaxed):** **`MOE_ROUTER_CASCADE` remains the current evidence-supported hypothesis**, NOT conclusive proof that Zwaan has no numerical defect. Substantial hybrid-to-CPU oracle divergence exists on **both non-repacked (`oo0_rp0` `cos=0.7332`, `oo1_rp0` `cos=0.7034`) and repacked (`oo0_rp1` `cos=0.6980`) paths** even though pure-CPU matches `llama.cpp 1579b02` CPU `0.000e+00` and `oo0_rp1 == oo1_rp1` `0.000e+00`. Numerical acceptance criteria are NOT relaxed; `ZWAAN_CPU_REPACK=1` remains **opt-in** (`Q4_0`/`Q4_K` only), **`Q2_K` repack remains disabled**, and further hybrid numerical divergence investigation is tracked in **Z5.2**.

### Post-Reboot Adaptive Planner & Regression Gate (`244412c`)

- **Planner (`zwaan plan --adaptive --probe-ddr --pcie-h2d-gbs 3.13 --target-decode-tok-s 40 --json`, isolated `ZWAAN_RUNTIME_DIR`, `f16` default, `partially_calibrated_analytical`):**
  - `olmoe-1b-7b-0924-instruct-q2_k.gguf` (`n_ctx=2048`, `ram_avail_gib=27.9`): `full_gpu_resident`, `implemented_executable`, `vram_bandwidth_bound`, `3.36 ms/tok`, `repack_temp_mib=0.0`.
  - `gemma-4-26B_q4_0-it.gguf` (`n_ctx=4096`, `ram_avail_gib=27.9`): `native_moe_cpu_experts`, `implemented_executable`, `ddr_bandwidth_bound`, `27.23 ms/tok`, `repack_temp_mib=12251.3`.
  - `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (`n_ctx=4096`, `ram_avail_gib=28.0`): `cpu_only`, `implemented_executable`, `storage_io_bound`, `912.68 ms/tok`, `repack_temp_mib=17280.0`.
- **Regression gate (post-reboot on `244412c`):** `test_zwaan_c99_abi` `PASS`, `test_zwaan_z4_hybrid --gpu` `690 PASS, 0 FAIL` (`worst_max_abs=2.231e-05`), `test_zwaan_z43_moe_qsa --only-olmoe --only-qsa` `113 PASS, 0 FAIL`, `test_zwaan_z4_hetero_kv --gpu` `24 PASS, 0 FAIL` (`#52` skipped), `test_zwaan_z4_architectures --gpu` `264 PASS, 0 FAIL`, Rust `94 passed, 0 failed, 7 ignored` (`NO_PROXY=127.0.0.1,localhost`), Python `153 passed, 24 skipped, 4 subtests passed in 6.62s`. (`compute-sanitizer memcheck` and `ASan+UBSan` ran pre-reboot on the same `244412c` binaries and were not re-run post-reboot.)
