# Z10-A.3 — Competitive Architecture Comparison & Clean-Room Opportunities

> **Date:** 2026-12-26 | **Owner:** `z10a` (exclusive competitive intelligence owner per `COORDINATION.md`)  
> **Zwaan Baseline:** `origin/main` @ `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`libggml` pin `1579b02545274244eb159d204218d8dfab37baf0`, zero CUDA/local GGML patches — note CPU CI/release applies `ggml-cpu-q40-repack-pr33386.patch` per historian `#10` — 47-symbol C ABI, Apache-2.0)  
> **Companion Ledger (12-field per-finding audit):** [`04a-competitive-findings-ledger.md`](04a-competitive-findings-ledger.md)  
> **Prior Audits (NOT duplicated here):** [`z5-competitive-architecture-study.md`](../z5-competitive-architecture-study.md) (Issue `#72` FerrousLLM `v0.3.1` @ `e0fa06ac`), [`cross-engine-research-matrix.md`](../../plans/cross-engine-research-matrix.md), [`project-zero-cpu-inference.md`](../project-zero-cpu-inference.md) (`ebb87b1`), and read-only `basalt-engine-research.md` (`709fb5c`).

## Epistemic Status & Guardrails

- **Tags:** `VERIFIED` (direct repo inspection or confirmed public GitHub/license listing), `UNPINNED_FROM_SEARCH` (repo/release verified via web search without exact HEAD commit SHA), `NOT_INSPECTED` (source tree not directly cloned/read), `SOURCE_UNAVAILABLE` (paper/concept public, standalone source absent), `UNVERIFIED_EXTERNAL_CLAIM` (vendor README/blog benchmark not independently reproduced under Zwaan's matched-hardware / `nootxlm` protocol), `NON_OSI_LICENSE` (custom source-available terms with commercial restrictions).
- **Zero fabrication:** No unverified commit SHAs, file paths, or benchmark speedups are stated as fact. Zero third-party code was copied or executed. Zero hardware lock (`/tmp/zwaan-global-hw.lock`) was held.
- **License safety:** Recommendations below are strictly clean-room independent algorithms/designs compatible with Zwaan's Apache-2.0 license, zero-patch `libggml` substrate (`1579b02`), and 47-symbol C ABI.

---

## 1. Verified Project Registry (17 Named + 4 Emerging Peers + 1 Sub-Project)

> **Summary Counts:** 22 registry entries checked across 21 distinct ecosystems (17 named + `PowerInfer-2` split row + 4 emerging peers). **21 public source repositories verified** (**20 OSI-permissive** + **1 custom non-OSI source-available**, `RustingStrata License 1.0`), **1 `SOURCE_UNAVAILABLE`** (`PowerInfer-2` standalone mobile NPU/flash engine source). Prior audits `jesdga95/basalt` (`709fb5c`, MIT, Blackwell-only) and `shifulegend/project-zero` (`ebb87b1`, MIT) are cross-referenced below without re-audit.

| # | Project | Public Repository URL | SPDX / License | Verified Commit SHA / Version | Status | Primary Stack & Role |
|---|---|---|---|---|---|---|
| 1 | **llama.cpp** | <https://github.com/ggml-org/llama.cpp> | `MIT` (bundled 3rd-party notices) | Pin `1579b02545274244eb159d204218d8dfab37baf0`; Z5 `de66854b32405bd7a174e32a4b7f6782cc960ed9`; Dec 2026 `b13698`/`b13708` (`UNPINNED_FROM_SEARCH`) | `VERIFIED` | C++/GGML universal CPU/CUDA/ROCm/Vulkan/Metal/SYCL runtime |
| 2 | **vLLM** | <https://github.com/vllm-project/vllm> | `Apache-2.0` | Z5 `af29fcd74e3b5c26696e243227f9719f06afd4a1`; Dec 2026 `v0.36.0` (`UNPINNED_FROM_SEARCH`) | `VERIFIED` | Python/C++/CUDA server engine (PagedAttention, EPLB, MTP) |
| 3 | **SGLang** | <https://github.com/sgl-project/sglang> | `Apache-2.0` | Z5 `31290385b618978407e15314042cbe9cf40af727`; `v1.0` / `1.x` (`UNPINNED_FROM_SEARCH`) | `VERIFIED` | Python/C++/CUDA server (RadixAttention, HiCache, DeepEP MoE) |
| 4 | **TensorRT-LLM** | <https://github.com/NVIDIA/TensorRT-LLM> | `Apache-2.0` (core; TensorRT SDK/bins proprietary) | `v1.x` (`v1.2.0+` cited; latest SHA `UNPINNED_FROM_SEARCH`) | `VERIFIED` | NVIDIA server compiler/PyTorch runtime (EP, KV Manager V2) |
| 5 | **ExLlamaV2 / ExLlamaV3** | <https://github.com/turboderp-org/exllamav2> (archived)<br><https://github.com/turboderp-org/exllamav3> (active) | `MIT` (both) | EXL3 `v1.x` (`v1.7.0` cited; SHA `UNPINNED_FROM_SEARCH`) | `VERIFIED` | Python/CUDA(+ROCm Linux) consumer GPU, EXL3 trellis quant |
| 6 | **MLX (`mlx-lm`)** | <https://github.com/ml-explore/mlx-lm> | `MIT` | Tag/SHA `UNPINNED_FROM_SEARCH` | `VERIFIED` | Python/Metal Apple Silicon UMA, quantized/rotating KV |
| 7 | **MLC-LLM** | <https://github.com/mlc-ai/mlc-llm> | `Apache-2.0` | Tag/SHA `UNPINNED_FROM_SEARCH` | `VERIFIED` | Apache TVM compiled runtime (CUDA/ROCm/Vulkan/Metal/WebGPU/mobile) |
| 8 | **Candle** | <https://github.com/huggingface/candle> | `MIT OR Apache-2.0` | No formal GH releases; crates.io / `main` (`UNPINNED_FROM_SEARCH`) | `VERIFIED` | Rust ML tensor framework (CUDA/Metal/CPU, GGUF/GPTQ/AWQ) |
| 9a | **PowerInfer** (+ SmallThinker) | <https://github.com/SJTU-IPADS/PowerInfer><br><https://github.com/Tiiny-AI/PowerInfer><br><https://github.com/SJTU-IPADS/SmallThinker> | `MIT` (PowerInfer)*<br>`Apache-2.0` (SmallThinker) | Tag/SHA `UNPINNED_FROM_SEARCH` | `VERIFIED` | C++/CUDA activation-sparse CPU/GPU engine & sparse MoE models |
| 9b | **PowerInfer-2** | Paper: <https://arxiv.org/abs/2406.06282> (ref via `Tiiny-AI/PowerInfer`) | Paper `CC BY 4.0`; code ecosystem unclear | N/A | **`SOURCE_UNAVAILABLE`** | Smartphone NPU/flash neuron-cluster paper; no standalone public PowerInfer-2 repo verified |
| 10 | **KTransformers** | <https://github.com/kvcache-ai/ktransformers> | `Apache-2.0` | `v0.7.2` (SHA `UNPINNED_FROM_SEARCH`) | `VERIFIED` | Python/C++/CUDA heterogeneous CPU/GPU MoE (Intel AMX/AVX-512) |
| 11 | **ik_llama.cpp** | <https://github.com/ikawrakow/ik_llama.cpp> | `MIT` | Rolling fork; SHA `UNPINNED_FROM_SEARCH` | `VERIFIED` | C++/CUDA/CPU fork of `llama.cpp` (custom IQ quants, MLA, MTP) |
| 12 | **Keyhole** | <https://github.com/iTroy0/Keyhole> | `Apache-2.0` (`NOTICE`: `CC BY-SA` WikiText-2 fixture) | Tag/SHA `UNPINNED_FROM_SEARCH` | `VERIFIED` | Pure Rust + custom Vulkan shaders; 3-tier VRAM/RAM/NVMe MoE |
| 13 | **RustingStrata** | <https://github.com/RustingStudio/RustingStrata> | **`RustingStrata License 1.0`** (`NON_OSI_LICENSE` — see §4.2) | `v1.8.6`–`v1.8.9` cited (SHA `UNPINNED_FROM_SEARCH`) | `VERIFIED` | Pure Rust + NVRTC CUDA (`cudarc`) / Vulkan hybrid MoE engine |
| 14 | **inkling-ios** | <https://github.com/kevindechang/inkling-ios> | `Apache-2.0` (model weights separate Model AUP) | Tag/SHA `UNPINNED_FROM_SEARCH` | `VERIFIED` | Patched `llama.cpp` CPU-only iOS MoE flash streaming |
| 15 | **FerrousLLM** (`#72` delta) | <https://github.com/rohitrppatil9188/ferrous-llm> | `Apache-2.0` (no `NOTICE` seen in `e0fa06ac`; re-check `v0.4.1`) | Z5 `e0fa06ac77e11f03ab16c3b9030ef09276437fcc` (`v0.3.1`); latest `v0.4.1` (`UNPINNED_FROM_SEARCH`) | `VERIFIED` | 0-crate pure Rust + custom CUDA PTX + AVX-512/AVX2 + Linux `O_DIRECT` |
| 16 | **Burn** | <https://github.com/tracel-ai/burn> | `MIT OR Apache-2.0` | `v0.22.1` / `v0.22.x` (`burn-lm` archived late 2026; SHA `UNPINNED_FROM_SEARCH`) | `VERIFIED` | Rust DL framework + CubeCL multi-backend JIT compiler |
| 17 | **clumsy-tensor** | <https://github.com/Wireless4024/clumsy-tensor> | `MIT OR Apache-2.0` (`NOTICE.md` cites PyTorch/ATen/FA2/GGML) | `v0.1.0` alpha (SHA `UNPINNED_FROM_SEARCH`) | `VERIFIED` | Nightly Rust single-source kernel compiler (CUDA/HIP/SPIR-V/WGPU) |
| 18 | **mistral.rs** *(peer)* | <https://github.com/EricLBuehler/mistral.rs> | `MIT` | `v0.9.5` / `v0.9.x` (SHA `UNPINNED_FROM_SEARCH`) | `VERIFIED` | Rust serving engine (ISQ, PagedAttention, prefix cache, MoE) |
| 19 | **FlashInfer** *(peer)* | <https://github.com/flashinfer-ai/flashinfer> | `Apache-2.0` | Z5 `7bfe2eb0c69a13f344ca093da7d30a0cf3d8c74`; `v0.7.8` (`UNPINNED_FROM_SEARCH`) | `VERIFIED` | CUDA kernel lib (Paged/Ragged KV, Autotuner v2, MegaMoE) |
| 20 | **Mooncake** *(peer)* | <https://github.com/kvcache-ai/Mooncake> | `Apache-2.0` | `v0.3.x` (SHA `UNPINNED_FROM_SEARCH`) | `VERIFIED` | Disaggregated KV Transfer Engine (RDMA/TCP/POSIX shm) & Store |
| 21 | **AirLLM** *(peer)* | <https://github.com/lyogavin/airllm> | `Apache-2.0` | Tag/SHA `UNPINNED_FROM_SEARCH` | `VERIFIED` | Python layer-by-layer disk/mmap streaming for `<4 GB` VRAM |

*\*License correction:* `cross-engine-research-matrix.md:145` previously wrote "PowerInfer (Apache-2.0)". Public `SJTU-IPADS/PowerInfer` and `Tiiny-AI/PowerInfer` root `LICENSE` files are **MIT** (`SJTU-IPADS/SmallThinker` is **Apache-2.0**). Flagged here for provenance accuracy.

---

## 2. Capability Comparison Matrix (8 Technical Focus Areas)

Legend: `YES` = implemented/primary strength · `PARTIAL` = optional, narrow-HW, or experimental · `LIMITED` = weak/secondary/unsuitable for target · `NO` = absent · `?` = unverified without source inspection.

| Engine / Baseline | 1. Low-VRAM (`<8 GB`) | 2. Hetero CPU/GPU | 3. MoE Offload & Residency | 4. Adaptive Scheduling | 5. KV Compress / Quant / Paged | 6. Kernel Dispatch / Autotune | 7. Speculative / MTP | 8. Streaming / Storage-Backed |
|---|---|---|---|---|---|---|---|---|
| **Zwaan `6c909ff7`** *(baseline)* | **YES** (4 GB RTX 3050 Ti proven) | **YES** (split-tier, P-core pool, DMA overlap) | **YES** (decayed LFU, ARGETRC, layer-major prefill) | **PARTIAL** (Rust DDR sweep + C++ 16 MiB H2D probe; no D2H/Rust bridge) | **PARTIAL** (paged KV slab, Q8_0/F16, radix prefix trie; no blk-tbl FA yet) | **PARTIAL** (GGML `fattn`, `SIGILL`-safe ISA, 256-slot graph LRU; no indirect MoE graph / autotuner) | **NO** (deferred Z9 `#44`) | **PARTIAL** (`O_DIRECT` PLE I/O; non-PLE mmap/pread) |
| **llama.cpp** (`b13698+`) | YES | YES (`-ot`, `-ncmoe`, share) | YES (`--moe-cache-mib`, `--moe-cache-fit`) | PARTIAL (heuristic + Python tune script) | PARTIAL (quant KV, cell shift; no true multi-seq blk-tbl) | YES (multi-backend + `GGML_CPU_ALL_VARIANTS`) | YES (draft/ngram/MTP) | PARTIAL (`mmap`; `#35518` skips prefetch) |
| **vLLM** (`v0.36.0`) | NO (server-oriented) | PARTIAL (`--cpu-offload-gb`, UVA) | PARTIAL (EPLB slot tiers; HBM focus) | YES (continuous batching, preemption) | YES (PagedAttention, FP8 KV, APC, connectors) | YES (FA4/FlashInfer/CUTLASS/Marlin) | YES (n-gram, EAGLE, DFlash, MTP) | PARTIAL (KV offload connectors) |
| **SGLang** (`v1.x`) | NO (server-oriented) | LIMITED (HiCache host KV) | PARTIAL (EP, DeepEP; multi-GPU focus) | YES (continuous batching, DP attn) | YES (RadixAttention + HiCache L1–L3) | YES (FlashInfer, MegaMoE, blockscale) | YES (EAGLE/MTP) | YES (HiCache → 3FS/Mooncake/file) |
| **TensorRT-LLM** (`v1.x`) | NO (NVIDIA server) | LIMITED (KV host offload) | PARTIAL (EP, NVLink AlltoAll) | YES (in-flight batching, disagg) | YES (KV Manager V2, FP8/MLA, connectors) | YES (compiled tactics, TensorRT) | YES (MTP, draft) | PARTIAL (KV Connector API) |
| **ExLlamaV3** (`v1.7.0`) | PARTIAL (EXL3 low-bit; 1-GPU bias) | LIMITED (MoE CPU offload) | PARTIAL (MoE offload + EP) | PARTIAL (continuous batching, TabbyAPI) | YES (2–8 bit KV quant incl. Q4/Q8) | PARTIAL (CUDA + ROCm Linux) | YES (speculative) | NO |
| **MLX (`mlx-lm`)** | PARTIAL (Apple UMA only) | NO (unified memory) | PARTIAL (in-UMA MoE, NVFP4) | LIMITED (single/basic server) | YES (`QuantizedKVCache`, rotating, KVSplit) | LIMITED (Metal `mx.fast`) | PARTIAL | NO |
| **MLC-LLM** | YES (mobile/edge/WebGPU) | LIMITED (single-device TVM) | LIMITED | YES (TVM serving engine) | YES (`PagedKVCache`) | YES (Apache TVM compiled schedules) | PARTIAL | NO |
| **Candle** | PARTIAL (GGUF/GPTQ/AWQ) | LIMITED | PARTIAL (basic Mixtral/Qwen MoE) | NO (library) | LIMITED | LIMITED (manual Rust/CUDA/Metal) | NO | NO |
| **PowerInfer** (MIT) | YES (consumer GPU + RAM) | YES (hot GPU / cold CPU neurons) | PARTIAL (activation-sparse, not raw GGUF MoE) | LIMITED (offline-profiled static split) | LIMITED | LIMITED (custom sparse kernels) | NO | NO (`PowerInfer-2` NPU/flash `SOURCE_UNAVAILABLE`) |
| **KTransformers** (`v0.7.2`) | PARTIAL (needs big host RAM) | YES (GPU attn + CPU AMX/AVX-512 MoE) | YES (static/hybrid MoE offload) | PARTIAL (SGLang integration) | PARTIAL (via SGLang backend) | PARTIAL (AMX/AVX-512 kernels) | PARTIAL (via host) | NO |
| **ik_llama.cpp** | YES | YES (CPU/CUDA MoE split) | PARTIAL (IQ/MLA/offload; `-rtr` CUDA caveat) | LIMITED (`llama-server` lineage) | PARTIAL (quant KV, MLA) | PARTIAL (AVX2/NEON/CUDA only) | YES (MTP, DFlash) | PARTIAL (`mmap`) |
| **Keyhole** | PARTIAL (tested 16 GB; arch scales) | YES (Vulkan GPU \|\| AVX-512/AVX2 CPU) | YES (3-tier VRAM/locked-RAM/NVMe) | LIMITED (1 request at a time) | PARTIAL (`>131K` switches K to F16) | PARTIAL (hand-written Vulkan + events) | NO | YES (on-demand NVMe tier) |
| **RustingStrata** (`v1.8.x`) | PARTIAL (12 GB ref; low-VRAM design) | YES (CUDA/Vulkan GPU \|\| CPU experts) | YES (adaptive live expert placement) | PARTIAL (multi-req batching) | PARTIAL (`--kv-host`, `--kv q5`) | PARTIAL (NVRTC `cudarc` + Vulkan) | YES (MTP draft heads) | PARTIAL (`mmap` shards) |
| **inkling-ios** | YES (`~4.3 GB` mobile RAM claim) | NO (CPU-only iOS) | YES (hot RAM + cold flash experts) | NO | LIMITED | NO (patched `llama.cpp` ARM) | NO | YES (flash expert streaming) |
| **FerrousLLM** (`v0.4.1`) | YES (4 GB VRAM proven by author) | YES (VRAM hot \|\| CPU warm in-place) | YES (3-tier VRAM/RAM/NVMe + shadow scratch) | PARTIAL (fixed-cap indirect CUDA graphs) | LIMITED (no QSA; `v0.3.1` clamped 2K) | PARTIAL (custom `sm_75` PTX, fast_math) | YES (MTP, DFlash2) | YES (Win32 `NO_BUFFERING` + Linux `O_DIRECT`) |
| **Burn** (`v0.22.x`) | LIMITED | LIMITED | NO (general DL framework) | NO | NO | YES (CubeCL JIT fusion across backends) | NO | NO |
| **clumsy-tensor** (`v0.1.0`) | LIMITED (alpha) | PARTIAL (explicit per-tensor device + async xfer) | NO (alpha limitation) | NO | LIMITED (fwd attention) | PARTIAL (single-source Rust → PTX/SPIR-V) | NO | NO |
| **mistral.rs** (`v0.9.5`) | YES (ISQ on-the-fly quant) | PARTIAL (layer device map) | PARTIAL (MoE + layer offload) | YES (continuous batching) | YES (PagedAttention + prefix cache) | PARTIAL (CUDA/Metal/CPU) | PARTIAL | NO |
| **FlashInfer** (`v0.7.8`) | NO (library; SM80–SM107 focus) | NO | PARTIAL (MegaMoE / EP multi-GPU) | NO (kernel lib) | YES (Paged/Ragged KV, FP8/NVFP4) | YES (Autotuner v2 + persistent cache) | PARTIAL (draft kernels) | NO |
| **Mooncake** (`v0.3.x`) | NO (cluster-scale) | LIMITED (DRAM/POSIX shm) | PARTIAL (EP connector ecosystem) | PARTIAL (PD disaggregation) | PARTIAL (distributed KV store) | NO (transfer fabric) | NO | YES (distributed DRAM/SSD pool) |
| **AirLLM** | YES (`<4 GB` even 70B claim) | NO (GPU compute, disk stream) | NO (dense layer-by-layer) | NO | NO | NO (Python/PyTorch/bnb) | NO | YES (1-layer `mmap` disk stream) |

---

## 3. Issue `#72` Delta Deep-Dive — FerrousLLM (`v0.3.1` `e0fa06ac` → `v0.4.0` / `v0.4.1`)

All `v0.3.1` (`e0fa06ac`) findings (0-crate pure Rust, `tiered.rs` non-decaying LFU, `shadow_scratch`, indirect-control CUDA graphs, `signal_host_flag`, `gpu_p0_keepalive`, `--use_fast_math`, missing `Drop` on `CudaContext`, absent `tuning/` raw logs) remain recorded in [`z5-competitive-architecture-study.md`](../z5-competitive-architecture-study.md) and are **not repeated here**. This section tracks strictly the **`v0.4.0` / `v0.4.1` delta** verified via public release notes/README:

| Dimension | Z5 Snapshot (`v0.3.1` @ `e0fa06ac`) | `v0.4.0` / `v0.4.1` Delta (`UNPINNED_FROM_SEARCH`) | Zwaan Z10 Impact |
|---|---|---|---|
| **OS Portability** | Windows-only (`CreateFileW` / `VirtualAlloc` / `kernel32.dll`; Linux `NOT_TESTED`) | **Native Linux `x86-64` support added** (PR #1 by `@delandtj`): `O_DIRECT` async unbuffered NVMe I/O, `mmap`/`munmap`, auto `nvcc` discovery | **Lifts the Z5 Linux benchmark blocker.** Matched Linux side-by-side testing becomes feasible once an exact commit SHA is pinned and source-audited for safety (`Drop`, `compute-sanitizer`, no hidden downloads). |
| **Model Architectures** | Narrow set (Qwen3/4, LFM2.5) | Expanded to **13 architectures**: adds **Gemma 2 & 3** (`split_qkv_fused`, `swiglu_fused`, LongRoPE/linear RoPE), **Phi-3 & Phi-4**, **Qwen 3.5 & 3.8** (SiLU GDN NormGate, PackBA), **DeepSeek-V2/V3/Moonlight** (MLA + 3-tier MoE + YaRN) | Validates demand for hybrid GDN/MLA + 3-tier MoE on laptops; Zwaan already uses `libggml` kernels covering these ops without maintaining 13 bespoke PTX model graphs. |
| **Quantization Formats** | Core K-quants only | Expanded to **23 GGML formats**, adding `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q4_1`, `Q5_1` | Zwaan's pinned `libggml` `1579b02` already covers these via `mmq`/`mmvq`/`mmid` with zero custom PTX drift. |
| **External Benchmarks** | Diverse-6 Windows V2 (`RTX 3050 4 GiB`) | Claims `38.8–40.9 T/s` on 25 GB `Qwen3-30B Q6_K` on RTX 4070 Linux laptop; `1.7×–2.8×` vs Ollama, `2.3×–3.3×` vs auto-fit `llama.cpp` | **`UNVERIFIED_EXTERNAL_CLAIM`**. Do not compare directly to Zwaan RTX 3050 Ti numbers; run only under Zwaan's `nootxlm` matched protocol (identical GGUF SHA-256, prompt IDs, warm/cold split). |
| **Packaging & Hardening** | Source build (`v0.3.1`), MSVC/CUDA | `v0.4.1` standalone ~3.2 MB Win binary (no Python/CUDA Toolkit); hardened tokenizer escaping & truncated-GGUF/OOM tests | Unverified whether `v0.4.1` fixes `v0.3.1`'s `max_ctx.min(2048)` clamp, non-decaying LFU, missing `CudaContext::Drop`, or absent `NOTICE` file (`NOT_INSPECTED` directly on `v0.4.1` tree). |

**Delta Verdict:** Compared to Z5, Zwaan `6c909ff7` **already closed** several gaps previously cited against Zwaan: decayed LFU + `lfu_hysteresis` + `ARGETRC` profiles (`engine/src/zwaan_expert_cache_lfu.cpp`), `O_DIRECT` + `POSIX_FADV_DONTNEED` + Win32 overlapped I/O for PLE (`engine/src/zwaan_ple_io_platform.cpp`), multi-threaded L3-exceeding DDR sweep (`hw_discovery/bandwidth.rs`), `SIGILL`-safe ISA (`zwaan_cpu_isa.cpp`), and zero-patch persistent thread pool. What **remains high-signal from FerrousLLM** is strictly: (1) `shadow_scratch` zero-eviction prefetch buffer, (2) indirect-control CUDA Graph MoE dispatch (`#34`), and (3) extending `O_DIRECT` unbuffered I/O beyond PLE to cold MoE shards when `model_bytes > avail_ram_bytes`.

---

## 4. Deep-Dives on Newly Verified Peers & Emerging Engines

### 4.1 Keyhole (`iTroy0/Keyhole` — `Apache-2.0`)
- **Architecture:** From-scratch Rust + hand-written **Vulkan** compute shaders paired with **AVX-512/AVX2** CPU kernels (`FMA`/`F16C`). Splits MoE models across 3 tiers: VRAM (attention + hottest experts), locked RAM (in-place CPU execution — **zero PCIe crossing for cold RAM experts**, synchronized via **Vulkan events** overlapping GPU command buffers), and on-demand NVMe SSD streaming for ultra-large models (e.g., ~102 GB `Qwen3.8-Flash-Next`). Supports `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`.
- **Published claims (`UNVERIFIED_EXTERNAL_CLAIM`):** Reference PC (RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB DDR5, NVMe): cites 4×–12× decode vs `llama.cpp`, `250–270 tok/s` on `Qwen4-35B-A3B`, `>1,400 tok/s` prefill at 100K ctx, KL `~1e-9` on gates.
- **Concrete limits & license note:** Single request at a time (`limits.md`); Linux is preview-only (RX 9070 XT / Radeon 890M); NVMe fragmentation degrades streaming speed; `>131K` ctx on `Qwen4-35B-A3B` falls back to 16-bit keys (output drift); non-reference GPUs/RAM largely unverified. `NOTICE` flags `CC BY-SA` licensing on WikiText-2 text fixture — do not ingest test fixtures without review.
- **Zwaan takeaway:** Confirms **zero-PCIe in-place CPU execution + locked RAM + event-based GPU/CPU overlap** is a cross-vendor win beyond CUDA. Note Zwaan already implements CUDA split-tier CPU/GPU overlap; Vulkan event-sync design informs future cross-vendor Zwaan readiness without abandoning `libggml`.

### 4.2 RustingStrata (`RustingStudio/RustingStrata` — **`RustingStrata License 1.0`**)
- **Architecture:** Pure Rust (`2024` edition, zero C++/`ggml`), dual **CUDA (runtime NVRTC via `cudarc`)** + **Vulkan** backend, GGUF MoE focus (Qwen, DeepSeek, GLM, Gemma, Flint). Runs overflow experts concurrently on CPU with **adaptive live expert placement** driven by routing patterns. Includes `--kv-host` / `STRATA_KV_HOST`, `--kv q5` KV quantization (`v1.8.6`), MTP draft heads, multimodal projectors, and OpenAI/Anthropic API server with parallel batching.
- **Published claims (`UNVERIFIED_EXTERNAL_CLAIM`):** Reference RTX 3060 12 GB + Ryzen 5 7600X + 32 GB RAM: cites `~113 tok/s` vs `~66.5 tok/s` `llama.cpp` on `Qwen3.6-35B-A3B` decode (`~1.7×`), while noting short-prompt prefill can trail alternatives.
- **License & Governance Warning (`NON_OSI_LICENSE`):** `RustingStrata License 1.0` (Vasyl Trefilov) allows commercial apps/APIs *using* it, **but prohibits selling, renting, or licensing the engine itself as a substitute**, and requires `"Uses RustingStrata by Vasyl Trefilov"` attribution. **STRICTLY NO code copying, adaptation, or dependency in Zwaan (Apache-2.0 engine + paid expertise model).** Eligible strictly for black-box matched benchmarking and high-level concept observation.

### 4.3 inkling-ios (`kevindechang/inkling-ios` — `Apache-2.0`)
- **Architecture:** Patched `llama.cpp` fork targeting CPU-only iOS (`iPhone 15 Pro`). Pins hot MoE experts in RAM and streams cold experts from device flash storage on demand; README cites "1-pass top-4 distillation" for memory-bounded mobile MoE execution.
- **Published claims (`UNVERIFIED_EXTERNAL_CLAIM`):** `~22.5 tok/s` median decode on a 26B MoE model within `~4.3 GB` peak RAM on iPhone 15 Pro.
- **Caveats & Zwaan takeaway:** Patches `llama.cpp` directly (conflicts with Zwaan's zero-patch GGML invariant); mobile flash endurance, OS thermal throttling, and model-weight Model AUP are unmeasured constraints. Conceptually reinforces tiered hot-RAM + cold-storage expert streaming for edge/UMA targets (`#71`).

### 4.4 clumsy-tensor (`Wireless4024/clumsy-tensor` — `MIT OR Apache-2.0`)
- **Architecture:** Nightly-Rust, hackable single-source tensor/autodiff library (`v0.1.0` alpha; largely AI-agent-authored under human direction). Compiles identical Rust kernel source to CPU (incl. extended precision), NVIDIA CUDA PTX via `rustc`/LLVM (no CUDA SDK needed), AMD HIP, and experimental SPIR-V/WGSL/WGPU/Vulkan. Explicit per-tensor device ownership with automatic async cross-device transfers. Ships `clumsy-inference` alpha server.
- **Caveats & license note:** Alpha maturity; complex MoE routing deferred to later milestones; requires nightly Rust + `llvm-tools`; `NOTICE.md` documents adapted PyTorch/ATen/FlashAttention-2/GGML components retaining original terms. **Not suitable as a Zwaan compute substrate** (replaces mature GGML with alpha nightly compiler), though its explicit typed-device-ownership + async transfer ergonomics are worth tracking.

### 4.5 Burn (`tracel-ai/burn` — `MIT OR Apache-2.0`)
- **Architecture:** Production-grade Rust DL framework (`v0.22.x`). `v0.21/0.22` removed backend generics from core user APIs in favor of runtime `Device` dispatch. Built on **CubeCL** (multi-vendor Rust GPU compute compiler with automatic JIT kernel fusion targeting CUDA, ROCm, Metal, Vulkan, WebGPU, CPU LLVM). Note separate `burn-lm` repo was **archived in late 2026**.
- **Caveats & Zwaan takeaway:** General training+inference framework, not a specialized low-VRAM MoE/GGUF offload runtime; lacks mature GGUF K-quant/I-quant MoE split-tier offload and adds CubeCL JIT compilation overhead. Worth studying only for runtime `Device` API ergonomics and cross-vendor shader fusion ideas.

### 4.6 Selected Emerging Peers (Summary)
- **`mistral.rs` (`v0.9.5`, `MIT`):** Strongest Rust serving peer — combines **ISQ** (on-the-fly SafeTensors quantization without pre-converted GGUF), **PagedAttention + prefix caching**, continuous batching, and multimodal pipelines. High UX relevance for zero-prep model onboarding, though lacks Zwaan's low-VRAM PCIe/DDR MoE residency sophistication.
- **`FlashInfer` (`v0.7.8`, `Apache-2.0`):** Industry-standard CUDA kernel library; **Autotuner v2** + persistent hardware-keyed tuning cache is the cleanest architectural blueprint for Zwaan's future kernel dispatch cache. Core kernels (FP8/NVFP4/MLA/MegaMoE) skew heavily toward SM80–SM107 servers, not SM75/SM86 4 GB laptops.
- **`Mooncake` (`v0.3.x`, `Apache-2.0`):** Disaggregated PD serving **Transfer Engine** (`TENT`) + distributed DRAM/SSD **Mooncake Store** (RDMA/TCP/POSIX shm). Relevant conceptually only to future Zwaan multi-node/distributed KV caching; out of scope for single-host Z10-B.
- **`AirLLM` (`Apache-2.0`):** Pure-Python single-layer `mmap` disk streaming (`<4 GB` VRAM even for 70B dense claims, optional `bitsandbytes`). Useful strictly as the extreme lower bound of VRAM-vs-latency trade-off: streaming full dense layers per token hits NVMe I/O walls and is orders of magnitude slower than split-tier MoE residency.

---

## 5. Already-Present Guards in Zwaan `6c909ff7` (Do Not Rebuild)

Before designing Z10-B work, these competitive mechanisms are **already implemented** in `6c909ff7`:
- **Decayed LFU + hysteresis + ARGETRC profile loader + background promoter thread + refcount eviction guard:** `engine/src/zwaan_expert_cache.cpp`, `engine/src/zwaan_expert_cache_lfu.cpp`. *(Fixes FerrousLLM `v0.3.1` non-decaying LFU poisoning.)*
- **Split-tier hybrid MoE decode (GDN + QSA + HyperConn + overlapped PLE):** `engine/src/zwaan_moe_split_hybrid.cpp`, `zwaan_moe_split_exec.cpp`.
- **Direct unbuffered I/O (`O_DIRECT` + `POSIX_FADV_DONTNEED` + macOS `F_NOCACHE` + Win32 `FILE_FLAG_OVERLAPPED`):** `engine/src/zwaan_ple_io.cpp`, `zwaan_ple_io_platform.cpp` *(currently PLE-scoped)*.
- **Multi-threaded L3-exceeding DDR bandwidth sweep:** `rust/crates/zwaan-core/src/hw_discovery/bandwidth.rs`.
- **Execution-verified `SIGILL`/SEH-safe CPU ISA probe & P-core pinning:** `engine/src/zwaan_cpu_isa.cpp`, `zwaan_platform.h`.
- **Radix compressed prefix-cache trie:** `rust/crates/zwaan-core/src/scheduler/prefix_cache/trie.rs`.
- **Zero-patch persistent thread pool (`poll=5`, adaptive `poll=0`) & checked adaptive planner:** `engine/src/zwaan_qwen2_eval.cpp`, `rust/crates/zwaan-core/src/planner/adaptive.rs`.
- **C++ live pinned PCIe H2D probe (16 MiB) & 256×64B LRU `graph_meta_buf_` buckets:** `engine/include_internal/zwaan_adaptive_exec.h:206-242` (H2D-only; lacks D2H, pageable variant, and Rust bridge; `:244-250` still uses 32 MiB ST DDR probe), `engine/src/zwaan_qwen2_create.cpp:672-675`, `engine/src/zwaan_qwen2_graph.cpp:152-177`.

---

## 6. Top Clean-Room Architecture Opportunities for Zwaan Z10-B

All 8 opportunities strictly preserve: **Apache-2.0**, **zero `libggml` patches (`1579b02`)**, **47-symbol C ABI** (no breaking signature changes; internal or additive-config only), and **zero new runtime dependencies**.

| Rank | Clean-Room Opportunity | Conceptual Reference(s) | Zwaan Target / Issue | Expected Bottleneck Impact | Risk / Cost |
|---|---|---|---|---|---|
| **1** | **Extend existing C++ H2D PCIe probe to D2H + pageable + Rust bridge (`#29`)** | FerrousLLM (`DESIGN.md`), Keyhole, `project-zero` (`bw_probe`) | `#29` (`zwaan_adaptive_exec.h:206-242` already probes pinned H2D; `hw_discovery/gpu.rs` still uses theoretical `estimate_pcie_bw_gbs`) | Replaces theoretical link-speed ceilings in Rust planner with measured H2D/D2H; prevents misrouting RAM experts over slow Gen3 x4 PCIe when DDR4 is faster | Low cost, pure reuse of existing C++ probe + bridge; zero ABI change |
| **2** | **Zero-eviction `shadow_scratch` prefetch staging slots for RAM→VRAM expert promotion** | FerrousLLM `v0.3.1`/`v0.4.x` (`tiered.rs` concept), Keyhole | `zwaan_expert_cache.cpp` / `zwaan_expert_cache_lfu.cpp` | Prevents mispredicted router lookahead prefetches from evicting warm VRAM experts | Low–Medium; bounded VRAM budget, explicit opt-in flag |
| **3** | **Indirect-control CUDA Graph dispatch for MoE expert pointers** | FerrousLLM (`MoeIndirectCtrl` concept), `llama.cpp` | `#34` (256-slot shape LRU already exists in `zwaan_qwen2_graph.cpp:152-177`; indirect expert pointers still missing) | Cuts per-token MoE launch overhead & remaining `910` re-captures when active expert pointers change every step | Medium–High; requires ping-pong slot ownership + strict Release fence + `compute-sanitizer` |
| **4** | **Extend existing `zwaan_ple_io` `O_DIRECT` + `F_NOCACHE` + overlapped Win32 engine to cold MoE shards (`model > avail_ram`)** | FerrousLLM (`O_DIRECT`), Keyhole (NVMe tier), `inkling-ios` | `zwaan_weight_loader.cpp` / `zwaan_ple_io_platform.cpp` | Eliminates OS page-cache bloat & swap storms on 31+ GiB models on 32 GiB laptops (probe Linux btrfs CoW fallback first!) | Medium; reuses existing Zwaan code (Rule of Three / Ponytail #2!) |
| **5** | **Persistent `(AttentionDispatchKey, hw_fingerprint)` autotuner/dispatch cache** | FlashInfer Autotuner v2, Burn runtime `Device` | `#33` / `#34` / `AttentionDispatchKey` | Caches optimal thread count, `poll`, `p3_min_tokens`, FA/non-FA choice & tile cap per machine; removes startup reprobing | Low; JSON/TOML cache in existing config dir, strict version+SHA invalidation |
| **6** | **True block-table paged attention + asymmetric K/V quantization (`K=Q8_0, V=Q4_0` / `Q5`)** | vLLM, FlashInfer, `mlx-lm` (KVSplit), RustingStrata (`--kv q5` concept) | `#30` (`zwaan_paged_kv_*`) | Shrinks KV VRAM on 4 GB GPUs so extra expert slots fit; reduces slab-scatter + dense mask overhead | Medium–High; requires verifying `#35` FP16-acc drift & perplexity gate (`<=0.1%`) |
| **7** | **Empirical MTP / zero-VRAM n-gram speculative gate with hybrid recurrent rollback** | vLLM, `llama.cpp`, `ik_llama.cpp`, FerrousLLM (honest 91→60 slot regression) | Z9 `#44` (`zwaan_recurrent_checkpoint.cpp`) | Upside on structured code/agent edits if VRAM surplus covers draft head (zero-VRAM n-gram first!) | Medium; must beat birthday-paradox MoE expert amplification on DDR4 |
| **8** | **Zero-PCIe Vulkan event-sync design study for future non-CUDA hybrid MoE** | Keyhole (Vulkan events), MLC-LLM (`PagedKVCache`) | Cross-vendor roadmap (post-Z10-B) | Extends split-tier CPU/GPU overlap to AMD/Intel GPUs via `libggml-vulkan` without CUDA lock-in | High (defer behind Z10-B CUDA/CPU priorities) |

---

## 7. Items Excluded / Deferred with Rationale

| Excluded / Deferred Item | Project(s) | Status | Rationale |
|---|---|---|---|
| Code reuse, porting, or dependency | **RustingStrata** | **EXCLUDED** | `RustingStrata License 1.0` is non-OSI (prohibits engine resale/substitution, mandates specific attribution). Incompatible with Apache-2.0 distribution; black-box concepts/benchmarks only. |
| Mobile NPU/flash engine source reuse | **PowerInfer-2** | **EXCLUDED** | `SOURCE_UNAVAILABLE` — no verified standalone public repository for smartphone/NPU flash engine. |
| Offline activation-profiling format (`.powerinfer`) | **PowerInfer** (MIT) | **EXCLUDED** | Breaks zero-prep GGUF UX; Zwaan uses online decayed-LFU + optional `ARGETRC` profiles instead. |
| Proprietary `.basalt` pack & Blackwell-only `sm_120a` NVFP4 | **Basalt** (`709fb5c`, MIT) | **EXCLUDED** | Zero `sm_75`/`sm_86` fast path; Basalt's own docs show GGUF `UD-Q4_K_XL` beating calibrated NVFP4 in KLD (`0.0675` vs `0.0966`). |
| EXL2 / EXL3 custom weight formats | **ExLlamaV2 / V3** (MIT) | **EXCLUDED** | Violates GGUF-only single-format invariant; ExLlamaV2 archived. (KV quant concepts retained in Opp #6.) |
| Wholesale custom CUDA PTX runtime & `--use_fast_math` | **FerrousLLM** (`e0fa06ac` / `v0.4.1`) | **EXCLUDED** | Violates zero-patch single-substrate `libggml` invariant, loses ROCm/Vulkan/Metal/CPU portability, risks numeric drift, lacks `compute-sanitizer` hygiene. |
| Silent `max_ctx.min(2048)` clamp / silent allocator step-down / non-decaying LFU | **FerrousLLM** (`v0.3.1`) | **EXCLUDED** | Directly violates Zwaan's fail-closed, no-silent-context-truncation & explicit resource-budget contracts. |
| Nightly-Rust kernel compiler / CubeCL DL framework replacement | **clumsy-tensor**, **Burn** | **EXCLUDED** | Replaces mature `libggml` with alpha nightly LLVM stack (`clumsy-tensor`) or general DL JIT framework (`Burn`, `burn-lm` archived). |
| Patched `llama.cpp` mobile fork | **inkling-ios** | **EXCLUDED** | Conflicts with zero-patch `libggml` invariant; mobile flash wear & iOS AUP out of desktop/server scope. |
| Python layer-by-layer dense disk streaming | **AirLLM** | **EXCLUDED** | Requires Python/PyTorch stack and hits NVMe I/O walls per token; far slower than split-tier MoE residency. |
| Cluster RDMA/PD disaggregation & proprietary TensorRT SDK | **Mooncake**, **TensorRT-LLM** | **DEFERRED** | Multi-node datacenter / proprietary binary SDK scope; unrelated to Zwaan's single-host low-VRAM / portable engine focus. |
| Unverified README/blog speedups (e.g., 4×–12× Keyhole, 38–40 T/s FerrousLLM, 113 T/s RustingStrata) | All external engines | **EXCLUDED AS CLAIMS** | Marked `UNVERIFIED_EXTERNAL_CLAIM`; never cite in Zwaan marketing/reports without matched-hardware `nootxlm` reproduction. |
| WikiText-2 text fixture in `Keyhole/NOTICE` | **Keyhole** | **EXCLUDED** | `CC BY-SA` share-alike terms; keep Zwaan test fixtures separate and cleanly licensed. |
