# Hardware Compatibility

Zwaan selects execution policies via **runtime hardware capabilities** rather than hardcoded GPU model names or fixed device indices. Platforms are classified into five explicit tiers so compile checks, hosted CI runs, and physical hardware tests are never conflated.

For the hub page, see [README.md](README.md). For release-specific verification notes, see [`../releases/v0.1.2.md`](../releases/v0.1.2.md) and [`../releases/v0.1.1-alpha.1.md`](../releases/v0.1.1-alpha.1.md).

## 1. Physically Verified

| Platform / Backend | Discovery Signals | Verified Scope & Caveats | Ledger |
| --- | --- | --- | --- |
| **Linux `x86_64` CPU (AVX2 / AVX-512)** | Sysfs topology, `/proc/meminfo`, PSI, cgroup v2 | Native GGUF loader, tokenizer, CPU inference, paged KV, Rust CI. Multi-thread DDR probing verified on `i5-11300H`. | [`../measurements/v3-integration/V3_INTEGRATION_REPORT.md`](../measurements/v3-integration/V3_INTEGRATION_REPORT.md) |
| **Linux NVIDIA CUDA — RTX 3050 Ti `4 GB` (SM 8.6)** | NVML (D3cold-safe) + CUDA runtime | Primary dev GPU: `Qwen2` dense (Z0–G3-P), Z3 continuous batching, Z5/Z6 MoE/hybrid (`v0.1.0-beta.4` / `beta.5` ran local CUDA `13.5`, not release CUDA `12.8`). **Z10-F, `v0.1.1-alpha.1` GLM, and `v0.1.2` were not re-run locally on SM 8.6.** Caveat: upstream GGML MMQ `initcheck` (`#36`). | [`../measurements/z6-final-report/REPORT.md`](../measurements/z6-final-report/REPORT.md) · [`../measurements/z10b-validation/b6-integrated-final-report.md`](../measurements/z10b-validation/b6-integrated-final-report.md) |
| **Linux NVIDIA CUDA — Tesla T4 `16 GB` (SM 7.5)** | NVML + CUDA runtime | Independent Colab cloud GPU (`CUDA 13.0`; release wheel packages CUDA `12.8`). Verified Z10-F 34-checkpoint sweep (`33/34 OK`, `plamo2` CPU-only), `v0.1.1-alpha.1` opt-in GLM, and **`v0.1.2` gates** (`OLMoE` ABBA, `Qwen4-35B 2K` + opt-in `overlap`, `LC-16K`, `z4_hybrid_gpu` `639/0`, `memcheck_z4_hybrid` & `memcheck_expert_cache_gpu` `0 errors`, `reused_substrate_integration_smoke` `SMOKE_OK` with `0.1.1a1` CUDA wheel). **Final `v0.1.2` `manylinux_2_28` wheel physical CUDA smoke, `LC-8K`, and `LC-32K` are `NOT TESTED`.** QST failed Wave 4 (`NO-GO`). | [`../releases/v0.1.2.md`](../releases/v0.1.2.md) · [`../research/zaef/14-r4-3-physical-gpu-validation-results.md`](../research/zaef/14-r4-3-physical-gpu-validation-results.md) |
| **Windows `x86_64` CPU & CUDA 12.8 SM 8.6 *(historical `v0.1.0-beta.2` only)*** | `GlobalMemoryStatusEx`, `nvidia-smi` fallback, WDDM reconciled VRAM | Physically tested in `v0.1.0-beta.2` on **RTX 3050 Ti `4 GB` (SM 8.6) + `Qwen2.5-0.5B-Instruct Q4_0` only** (`CUDA 12.8/13.5` coexistence, Unicode paths). **Not re-verified physically post-`beta.2`**; `SM 7.5`/`8.0`/`8.9` and non-Qwen2 native-engine Windows runs are `NOT_TESTED`. *(Community reports in [Discussion `#93`](https://github.com/zwaan-labs/zwaan-inference/discussions/93) by `@Alias4D` tested `v0.1.0-beta.4` `standalone_ephemeral` via `llama-server.exe`, not the native engine.)* | [`../architecture/windows-compatibility-matrix.md`](../architecture/windows-compatibility-matrix.md) · [`../releases/v0.1.0-beta.2.md`](../releases/v0.1.0-beta.2.md) |

## 2. Hosted CI (No Physical Hardware Sign-Off)

| Platform / Backend | Discovery Signals | CI Scope & Caveats | Ledger |
| --- | --- | --- | --- |
| **Windows `x86_64` CPU (MSVC, AVX2)** | `GlobalMemoryStatusEx` (no PSI/cgroup; `swap=0` semantics) | Portable ZIP (`windows-x86_64-cpu.zip`); no Windows PyPI wheel. Prior `beta.2` teacher-forced vs. Linux CPU: `15/16` (`fa=true`), `16/16` (`fa=false`). | [`../installation/windows.md`](../installation/windows.md) |
| **macOS `arm64` CPU (`macos-15`)** | `sysctlbyname`, `host_statistics64`, `kern.memorystatus_vm_pressure_level` | Unsigned, un-notarized `.tar.gz`; `Qwen2.5-0.5B Q4_0` (`47` ABI symbols, zero `libllama`). vs. Linux CPU: `12/13` (`fa=true`, step-12 near-tie margin `0.02244`), `16/16` (`fa=false`). Physical Mac `NOT_TESTED`. | [`../architecture/macos-compatibility-matrix.md`](../architecture/macos-compatibility-matrix.md) |
| **macOS `x86_64` CPU (`macos-15-intel`)** | `sysctlbyname`, `host_statistics64`, `kern.memorystatus_vm_pressure_level` | Unsigned, un-notarized `.tar.gz`; AVX2 portable, bit-exact (`16/16`) vs. Linux CPU on both `fa=true` and `fa=false`. Physical Mac `NOT_TESTED`. Runner retires Aug/Nov 2027. | [`../architecture/macos-compatibility-matrix.md`](../architecture/macos-compatibility-matrix.md) |

## 3. Compile-Only (Runtime `NOT_TESTED` Physically)

| Platform / Backend | Build Status | Caveats |
| --- | --- | --- |
| **Windows `x86_64` CUDA 12.8 ZIP** | Compile-only CI (`75-virtual;80-virtual;86-real;89-real`) | Requires external NVIDIA driver, `vc_redist.x64.exe`, and CUDA 12.8 runtime DLLs. Post-`beta.2` physical validation pending. |
| **macOS `arm64` & `x86_64` Metal** | Compiles with embedded shaders (`libggml-metal.so`) | Paravirtual Metal discovered `MTL0` (`integrated_uma` on `arm64`) and failed closed on `FlashAttention` because `has_simdgroup_mm == false` at `ggml-metal-device.m:1849` (not `GGML_PREC_F32`). Physical Apple Silicon validation needed. |
| **Linux NVIDIA CUDA — L4 (SM 8.9) / A100 (SM 8.0)** | Multi-arch PTX/SASS in CUDA 12.8 plugin | Prior Colab runs covered the legacy reference adapter only; physical native engine matrix is `HARDWARE_BLOCKED` / `NOT_TESTED`. |
| **AMD ROCm / HIP** | `GGML_HIP` / Docker `rocm 6.3.3` compile-only | No physical MI300X/RDNA runtime validation yet. See [`../plans/rocm-mi300x-validation-plan.md`](../plans/rocm-mi300x-validation-plan.md). |

## 4. Experimental

| Feature / Backend | Current Scope |
| --- | --- |
| **Intel Integrated GPU (Vulkan UMA)** | Sysfs + Vulkan ICD discovery and PCI dedup verified; P3/S1 RAM→RAM copies disabled; compute runtime experimental. |
| **macOS unsigned `.tar.gz` archives** | No Developer ID signature or notarization; hosted CI CPU only. |
| **GLM Tier-B/C Elastic Memory (`v0.1.1-alpha.1`)** | Opt-in default-OFF (`enable_glm_elastic=true` / `ZWAAN_GLM_ELASTIC=1`); physically verified on Tesla T4 SM 7.5 only. |
| **Adaptive Speculative Decoding / `Q4_0` KV / `ZWAAN_CPU_REPACK`** | Opt-in default-OFF; see [`../configuration/README.md`](../configuration/README.md). |
| **Multi-GPU (`zwaan_mgpu_*`) & Distributed (`zwaan_core::distributed`)** | `VERIFIED_SYNTHETIC` only; physical multi-GPU is `HARDWARE_BLOCKED`. |

## 5. Unsupported

- **Linux ARM64 prebuilt native wheels** (sdist installs pure-Python `ZwaanClient` only)
- **Windows and macOS PyPI wheels** (distributed via GitHub Releases archives only)
- **NVIDIA Blackwell (SM 10.0 / 12.0)** (no hardware access yet)
- **Physical multi-GPU / distributed inference**
- **QST Split-Tier Co-Execution** (research-only `NO-GO`, excluded from production engine)

## Architecture Registry vs. Physically Verified Models

From [`../architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) (rev `2026-12-28`, `159` entries, `33` primitives, `44` `ggml_type` enums):

| Backend | `VERIFIED_REAL_MODEL` | `VERIFIED_SYNTHETIC` | `PARTIAL` | `IMPLEMENTED_UNVERIFIED` | `HARDWARE_BLOCKED` | `UNSUPPORTED` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall entry status** | `45` | `112` | `2` | `0` | `0` | `0` |
| `cpu_x86_64` | `45` | `112` | `2` | `0` | `0` | `0` |
| `cuda_sm75` (Tesla T4) | `43` | `0` | `1` | `114` | `0` | `1` |
| `cuda_sm86` (RTX 3050 Ti) | `7` | `12` | `2` | `137` | `0` | `1` |
| `metal` / `rocm` / `vulkan` | `0` | `0` | `0` | `0` | `158` | `1` |

`PARTIAL` overall entries are `gemma4-moe` and `plamo2`. The registry holds `56` recorded `tested_checkpoints` entries; the remaining `112` architectures are synthetic contract tests only.

## Physical Device Deduplication

When one physical GPU appears simultaneously through CUDA and Vulkan, Zwaan normalizes its canonical lowercase PCI bus ID (`dddd:bb:dd.f`) and deduplicates VRAM accounting so the same memory pool is never budgeted twice.

## Consolidated Hardware & Checkpoint Validation Backlog (`NOT TESTED`)

Tracked here per project Issue Closure Policy (`2026-12-30`) after retiring hardware-only umbrella issues (`#42`, `#71`) and closing implementation-complete issues whose only remaining gate is physical hardware access. **Every entry below remains `NOT TESTED` or `VERIFIED_SYNTHETIC` until an owner-verified physical run report is attached.**

| Hardware / Checkpoint Combination | Prior Issue(s) | Current Status | Notes / Validation Kit |
| --- | --- | :---: | --- |
| Linux NVIDIA L4 (`SM 8.9`) — native Z1–Z9 | `#42` | `NOT TESTED` | Multi-arch CUDA 12.8 wheel includes `89-real`; prior runs used legacy reference only |
| Linux NVIDIA A100 (`SM 8.0`) — native Z1–Z9 | `#42` | `NOT TESTED` | CUDA 12.8 wheel includes `80-virtual` PTX |
| Linux NVIDIA Blackwell (`SM 10.0 / 12.0`) | `#42` | `NOT TESTED` | No physical hardware access |
| AMD ROCm / HIP (`MI300X` / RDNA) | `#42` | `NOT TESTED` | Compile-only (`rocm 6.3.3`); see [`../plans/rocm-mi300x-validation-plan.md`](../plans/rocm-mi300x-validation-plan.md) |
| Linux `aarch64` / ARM64 native CPU | `#42` | `NOT TESTED` | Prebuilt wheels not shipped; source build only |
| Physical Apple Silicon & Intel Mac — Metal GPU | `#71` | `NOT TESTED` | Paravirtual hosted `macos-15` Metal failed closed on `FlashAttention` (`has_simdgroup_mm == false` at `ggml-metal-device.m:1849`, not `GGML_PREC_F32`); physical Mac untested |
| Physical Apple Silicon & Intel Mac — CPU | `#71` | `NOT TESTED` | Hosted CI CPU verified only |
| Windows `x86_64` CUDA `SM 7.5 / 8.0 / 8.9` & non-Qwen2 | `#42`, `#69` | `NOT TESTED` | Post-`beta.2` Windows CUDA 12.8 ZIP is compile-only CI |
| Windows 11 hybrid CPU (`EfficiencyClass` P/E) & `>64` LP | `#33`, `#69` | `NOT TESTED` | CI runners are non-hybrid; MSVC `expf` L6 trace unrun |
| Windows `v0.1.0-beta.5+` `@Alias4D` cliff confirmation | `#96` | `NOT TESTED` | Verified on Linux planner + unit/CI tests; prior [Discussion `#93`](https://github.com/zwaan-labs/zwaan-inference/discussions/93) `v0.1.0-beta.4` runs were `standalone_ephemeral` (`llama-server.exe`), not native engine |
| `>=48 GB` RAM `Qwen4-35B-A3B` `pp=2080 > 2048` needle | `#28`, `#61` | `NOT TESTED` | SM75 T4 ran cleanly up to `8192/512` (`25.50 tok/s`, `32/32`) |
| Local RTX 3050 Ti (`SM 8.6`) Z10-F / `v0.1.1-alpha.1` GLM / `Gemma-4-26B` / `6`-sess `nootxlm` | `#26`, `#38` | `NOT TESTED` | Local thermal suspension active |
| Multi-GPU physical execution (`zwaan_mgpu_*`) | `#30`, `#42` | `NOT TESTED` | `VERIFIED_SYNTHETIC` only; use `tools/validation/z9_external_hw_kit.py` |
| Unreleased/unacquired real GGUFs (`phi3`, `phimoe`, `mistral3`, `openai-moe`, `MXFP4`, `deepseek32/4/41`, `glm-dsa/5-next`, `kimi-k3/k31`, `inkling2*`, clean `plamo2`, `bitnet-b1.58`, `Qwen3-Next`) | `#26`, `#27`, `#51`–`#55` | `VERIFIED_SYNTHETIC` | Synthetic contract parity only; differential `1579b02` runs pending released GGUFs |
| FerrousLLM Linux/Windows runtime comparison (`src/tiered.rs`) | `#72` | `NOT TESTED` | Static source study complete; Win32-only loader |
| Long-context (2K–64K) dense & hybrid recurrent state-reuse benchmark sweep | `#39` | `NOT TESTED` | Harness self-test and unit tests verified (`tools/bench/state_reuse_and_benny_suite.py`); physical GPU sweep pending combined campaign |
| Split-tier pinned-host alias (`cpu_pin_alias_buf_`), async prefill H2D streams, and pre-bound `gallocr` skip (`O6–O7`) | PR `#138` | `NOT TESTED` | CPU parity, negative allowlist/cancel/teardown checks, and 3/3 ASan+UBSan verified; physical CUDA/HIP/Metal/Vulkan `compute-sanitizer` (`memcheck`/`initcheck`) pending combined campaign |
| `O3` Rust DDR curve bridge | PR `#140` (`dd99fa5`) | `NOT TESTED` | CPU unit test + 23/23 CI verified; GPU host cold `context_create_ms` queued in `docs/validation/v01x-consolidated-gpu-validation-plan.md` Scope 4 `Exp 3` |
| `O5` split-decode `paged_delta` | PR `#140` (`7972a16`) | `NOT TESTED` | CPU parity verified (`test_zwaan_o3_o5_perf`, 23/23 CI); physical GPU split-decode queued Scope 4 `Exp 4` |
| `#127` `Qwen4-35B` `ec=off` reset isolation & `english-ref` replay | `#127`, PR `#141` (`d9e842c`) | `NOT TESTED` | `reset()` `hidden_capture_bufs_` hardened (`test_zwaan_reset_determinism` `86/0`, 23/23 CI); remaining T4 exit gates (`order_fresh_512_ec_off`, `n1_cand_replay_eng`) queued Scope 1 |
| `#34` clean-wheel SM75 JIT cache persistence | `#34` | `NOT TESTED` | `CUDA_CACHE_MAXSIZE=1 GiB` default unit-tested; clean-wheel 2-model T4 run queued Scope 3 |
| Long-context `Qwen4-35B-A3B UD-Q4_K_M` `2K/8K/16K/(32K)` + `64` gen T4 matrix (`capitaharlock`, Hugging Face) | Scope 8 validation plan | `NOT TESTED` | Protocol prepared in `docs/validation/v01x-consolidated-gpu-validation-plan.md` (not launched); physical T4 run pending maintainer approval |

## Reporting Your Hardware (Zero Telemetry)

Zwaan includes **zero automatic telemetry** and never uploads data. Generate a local anonymized report, inspect it, and paste it manually into [Discussions — Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports):

```bash
zwaan bench --share --hardware-only --markdown
```

Pass `--model /path/to/model.gguf` to include an anonymized benchmark profile (paths, usernames, PCI IDs, and tokens are stripped locally).
