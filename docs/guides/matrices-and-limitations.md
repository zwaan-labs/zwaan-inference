# Support Matrices, Known Limitations & `NOT_TESTED` Ledger (Z10-B.7 Items #8, #9, #10, #18)

> **Source baseline:** `e5c3b3f` (post-Z7.7/Z8/Z9 + Z10-B.1..B.6 `61c1824` measurements preserved below).  
> **Authoritative deep matrices:** [`docs/architecture/z8-capability-matrix.md`](../architecture/z8-capability-matrix.md) (15 dimensions, 20 model families) · [`docs/architecture/z8-format-quant-contract.md`](../architecture/z8-format-quant-contract.md) · [`docs/architecture/windows-compatibility-matrix.md`](../architecture/windows-compatibility-matrix.md) · [`docs/architecture/macos-compatibility-matrix.md`](../architecture/macos-compatibility-matrix.md).

---

## 1. Model Architecture Matrix Summary (#8)

*(Auto-refresh markers below are reserved for `tools/validation/generate_compat_docs.py` after Z10-F integration.)*

<!-- GENERATED:COMPAT_TABLE_START -->
| Family / `arch` | Native Status Label | Notes (`61c1824`, `ZERO_LIBLLAMA`) |
| --- | --- | --- |
| `qwen2`, `qwen3` (dense), `llama` (`SmolLM2-135M`), `gemma3` (`270M`), `olmoe` (`1B-7B`) | **`VERIFIED_REAL_MODEL`** | CPU + SM86 verified (`52/52` tokenizer exact across 9 local models incl. `gemma3` SPM; `olmoe` C ABI `n_cpu_moe`/`P3` wired). |
| `qwen35` (`0.8B` dense hybrid) | **`VERIFIED_REAL_MODEL`** | SM86 `KL=0.0`, `4/4` exact; decode gap `Z10B-53` (`162–166` vs `193–197 tok/s` pre-Z10B) open. |
| `gemma4` (`E4B` dense, `26B-A4B` MoE) | **`VERIFIED_REAL_MODEL`** (`E4B` CPU+SM86 `ngl=8`, `prune_shared`; `26B` CPU smoke / prior Z6) | `26B` Stage 4 live baseline `THERMAL_ABORTED` at `CPU=95°C`; SM75 post-Z8 `NOT_TESTED`. |
| `qwen4exp` (`Qwen4-35B-A3B` 3-shard) | **`PARTIAL`** | Z8 3-shard header/tokenizer verified; Z4/Z6 `pp=64` real; **`pp>2048` `HARDWARE_BLOCKED`** (`>=48 GB` RAM needed, `#28`). |
| `llama_moe`, `qwen2moe`, `qwen3moe`, `gemma2`, `olmo2`, `qwen35moe`, `qwen3next`, `phi3`, `phimoe`, `mistral3`, `openai-moe` (non-MXFP4), `deepseek2` (MLA) | **`VERIFIED_SYNTHETIC`** | Forward parity verified on synthetic fixtures (`memcheck` 0 err on Z8 suite). Real released checkpoints **`NOT_TESTED`**. |
| `llama4`, `mistral4`/`large4`, `qwen3.8`, `gemma`/`3n`, `inkling2*`, `kimi*`, `glm*`, `minimax*`, `falcon*`, `granite*`, `cohere2*`, `nemotron*`, `bitnet`, `mamba*`, `rwkv*`, `clip` (`mmproj`), `gemma4-assistant` (`mtp`) | **`UNSUPPORTED`** (fail-closed) | Return explicit `ZWAAN_STATUS_UNSUPPORTED`; zero silent fallback. |
<!-- GENERATED:COMPAT_TABLE_END -->

---

## 2. Format & Quantization Matrix (#9)

| Axis | Supported / Verified | Experimental / Synthetic-Only | Fail-Closed / Rejected |
| --- | --- | --- | --- |
| **Containers** | GGUF v2, v3, `split.*` shards, `quantize.imatrix.*` read-only (**`VERIFIED_REAL_MODEL`** `18/18` local files) | `zwaan_safetensors_loader.cpp` (wired in `engine/CMakeLists.txt`, **`VERIFIED_SYNTHETIC`**, Z10-B.3) | GGUF v1; AWQ/GPTQ direct load (no silent F16 dequant) |
| **Weight Quants** | `F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL` (**`VERIFIED_REAL_MODEL`** on disk) | `MXFP4` (`39`, `mul_mat`/`get_rows` CPU+SM86 **`VERIFIED_SYNTHETIC`**); `TQ1_0`/`TQ2_0` (CPU-only); `Q5_1`, `IQ3_*`, `IQ2_S`, `IQ4_XS` | `NVFP4` (`40`), `F8_E4M3` (`43`) non-scaled graphs; removed legacy types (`Q4_2/3`, `*_4_4/8`); implicit lossy LM-head requant (**`REJECTED`**) |
| **KV Cache Quants** | **`F16`** default (`#68`); **`Q8_0`** policy-gated (`hd<=256`, `FA!=off`, `qwen2.5-q4_k_m` SM86 `+8.114` PPL, `KL=0.0867`, `9/9`) | **`Q4_0` KV** (**`EXPERIMENTAL`**, OFF default; measured **`PPL 774.173`**, `KL=3.7120`, `Top-1=1/9` on `qwen2.5-q4_k_m` SM86!) | `BF16`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ*`, `MXFP4`, `NVFP4`, `FP8` KV; `F32` KV with FA ON |
| **Internal Layout** | GGML runtime layouts (read-only source); `ZwaanBlockQ4_0x8` native `Q4_0` (**`VERIFIED_SYNTHETIC`**, `36/0`, `mad=3.576e-07`, opt-in graph-wired in `ec940cf`) | `ZWAAN_CPU_REPACK=1` (`Q4_0`/`Q4_K` opt-in) or `native` (`ZwaanBlockQ4_0x8`), default OFF; interim `pr33386` CPU patch (`D-04`) | `CPU_REPACK` on `Q2_K` (**`REJECTED`**) |

---

## 3. Hardware & Backend Compatibility Matrix (#10)

| Platform / Backend | Status Label | Scope & Notes |
| --- | --- | --- |
| Linux `x86_64` CPU (`i5-11300H`, `AVX-512`/`VNNI`, `libggml-cpu-icelake.so`) | **`VERIFIED_REAL_MODEL`** | Primary CPU test host; `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`; interim `pr33386` patch active in CI wheels (`D-04`). |
| Linux `x86_64` NVIDIA `SM86` (`RTX 3050 Ti` 4 GB, local CUDA `13.5.79`, driver `620.85.02`, Dynamic Boost `60–90W`) | **`VERIFIED_REAL_MODEL`** | Primary GPU test host; release CI targets CUDA `12.8` wheel (not built/audited locally). |
| NVIDIA `SM75` (`Tesla T4` 16 GB, Colab) | **`NOT_TESTED`** post-Z8 | Prior `beta.1` verified; Z8/Z9/Z10-B re-run pending (`#42`). |
| NVIDIA `L4`/`A100`/`H100`/`Blackwell` (`8–80 GB`, multi-GPU) | **`HARDWARE_BLOCKED` / `NOT_TESTED`** | No physical access (`#42`, `#45`); Z9 multi-GPU is `VERIFIED_SYNTHETIC` only. |
| Windows `x86_64` CPU & CUDA `12.8` ZIPs | **`NOT_TESTED`** post-`beta.2` | `beta.2` verified `SM86` Qwen2.5 only; B.1 `BCryptGenRandom`/CUDA 13.x diagnostics uncompiled on Linux. |
| macOS `arm64`/`x86_64` CPU & Metal | **`NOT_TESTED`** (physical Mac / Metal) | Hosted CI CPU verified in `beta.3`–`beta.5`; Metal compile-only (`#71`). |
| AMD ROCm / HIP (`MI300X`/RDNA), Vulkan discrete/UMA, Linux ARM64 | **`HARDWARE_BLOCKED` / `NOT_TESTED`** | Docker digest pinned (`rocm 6.3.3`); physical GPU validation pending; no ARM64 prebuilt native wheel. |

---

## 4. Known Limitations & Open `NOT_TESTED` / `HARDWARE_BLOCKED` Register (#18)

1. **Interim `pr33386` CPU patch (`D-04`, `Z10B-40`):** `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (`SHA-256 9b1f8482...`) remains **`INTERIM_RETAINED`** across 6 CPU CI/release workflows + `scripts/build_backend.sh:162`. `ZwaanBlockQ4_0x8` is wired opt-in via `ZWAAN_CPU_REPACK=native` (`ec940cf`); remaining blockers are `Q4_K`/`Q2_K` native ports, real-model correctness + Colab C3 / `D-11` Exp C (`swap_delta==0`). Zero claims of "zero GGML patches" allowed while active.
2. **CPU thermal ceiling under `no_turbo=0 @ 4.4 GHz`:** On reference `i5-11300H` (`PL1=60W/PL2=64W`), sustained CPU-bound workloads hit the intact `CPU >= 95°C` abort gate due to verified Core 0/2 thermal saturation (`Core 0` `97°C / 15.5%`, `Core 2` `96°C / 3.6%`, final-5s package PROCHOT `35.2%` vs `Core 1/3 <= 66°C / 0%`, GPU `<= 56.6°C`). Affected runs (`qwen25_05b_cpu_z7`, `gemma4_e4b` `ngl=21`, `gemma4_26b_moe_cpu_z7`, `olmoe` live CPU A/B, Exp C) are marked `THERMAL_ABORTED / NOT_TESTED` pending `2026-12-27` cooling maintenance. Earlier immutable Stage 4 JSONs also carry `2.0×` HT-sibling-inflated `core_throttle_*_delta_sum` values (`package_throttle_*_delta` unaffected); fixed going forward in `env_telemetry.py` ([`thermal-watchdog-audit-and-reconciliation.md`](../measurements/z10b-validation/thermal-watchdog-audit-and-reconciliation.md)).
3. **Unobserved telemetry caveat (`D-11`):** *"A sampled measurement is not proof that a resource floor was continuously maintained."* Also `fan_rpm_sysfs=UNAVAILABLE` and `intel-rapl:0/energy_uj=UNAVAILABLE` (non-root) on reference laptop.
4. **C ABI / approval-gated items:** `isolation_domain` HTTP prefix-cache wiring (`Z10B-27`, `[ABI-APPROVAL-NEEDED #2]`), persistent KV manifest (`#31`), `n_tensor_overrides`/`adaptive_mtp`/MoE `PagedKvCache` (`Z10B-30`).
5. **Performance gaps / rejected ideas:** `Q4_0` KV (`EXPERIMENTAL`, off-default); legacy naive dynamic LRU (`NO-GO`, `D-02`); `Qwen3.5-0.8B` SM86 decode gap (`Z10B-53`); tiny P2/P3 TTFT overhead (`Z10B-54`); `500+` prefill tok/s remains exploratory stretch target (`D-06` — current unamortized PCIe Gen3 x4 streaming wall is strategy-scoped, not universal impossibility).
6. **External tooling / supply-chain checks not run locally:** `cargo-deny`, `reuse`, `syft`, `cosign`, `ruff`, Docker image builds, CUDA `12.8` wheel `cudart` audit, Windows `ggml-cuda.dll` `cudart` audit (`NOT_TESTED` locally; `ci.yml` runs `cargo-deny` on runners).
7. **Legacy G5 retirement (`#43`):** `BLOCKED` on `#26/#27/#28` real-checkpoint parity (`docs/security/g5-legacy-retirement-audit.md`).
8. **External competitive benchmarks (`Z10B-37`):** `FerrousLLM` (`e0fa06a`) and `ik_llama.cpp` remain `NOT_TESTED` locally (no unverified external README numbers advertised as Zwaan comparisons).
9. **Test files `>=1000L` deferred from B.1:** `rust/crates/zwaan-core/tests/v240_cross_vendor.rs` (`1177L`) and `rust/crates/zwaan-core/tests/z3_scheduler_suite.rs` (`1122L`).
10. **Integrated B.6 validation completed (`61c1824`, Stage 4):** `132/132` CMake, `20/20` C++ suites (incl. `test_zwaan_z2_boundary` `neg_detected=6/6, kv_byte_violations=0, rows=99`), `216/0` Rust, `4/4` Stage 4 parity-neutral A/B/A (`sw_d=0.0`), `D-11` Exp A/B `3/3 PASS`, Exp C `1/3` (`FAIL` thermal `96°C`, `sw_d=0.0`), Exp D `#1/#2/#3/#4/#6 PASS` / `#5/#7 NOT_TESTED` / `#8 HARDWARE_BLOCKED`, `#39` `2K–32K` cold (`64K NOT_TESTED`), `BENNY-9.3` disjoint SHA-256 sets verified (live MoE-CPU sweep `NOT_TESTED` under `95°C` gate), continuous `>=1.0 s` `>60W` GPU boost `NOT_TESTED` (B.0 bursts `0.543–0.771 s`). Full report: [`docs/measurements/z10b-validation/b6-integrated-final-report.md`](../measurements/z10b-validation/b6-integrated-final-report.md).
