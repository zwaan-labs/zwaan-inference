# Z10-A.3a — Competitive Findings Ledger (12-Field Technical Audit)

> **Date:** 2026-12-26 | **Owner:** `z10a`  
> **Companion Summary:** [`04-competitive-architecture-comparison.md`](04-competitive-architecture-comparison.md)  
> **Zwaan Baseline:** `origin/main` @ `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`libggml` pin `1579b02545274244eb159d204218d8dfab37baf0`)  
> **Protocol:** Every finding below carries all 12 required fields. Exact SHAs/paths appear **only** when verified from local inspected snapshots or repo docs; otherwise marked `UNPINNED_FROM_SEARCH` or `NOT_INSPECTED`. All external README/blog speedups are tagged `UNVERIFIED_EXTERNAL_CLAIM`. Zero third-party code copied.

## Findings Index

| ID | Engine | Technical Focus Area | Mechanism | Z10-B Action |
|---|---|---|---|---|
| `CF-01` | FerrousLLM (`v0.4.x` delta) | Streaming / Storage | Linux `O_DIRECT` + `mmap`/`munmap` + 13-arch / 23-quant parity | Reuse Zwaan `zwaan_ple_io` pattern for cold MoE |
| `CF-02` | FerrousLLM (`v0.3.1` ref) | MoE Offload / Prefetch | Zero-eviction `shadow_scratch` prefetch slots | Adapt concept in `zwaan_expert_cache` |
| `CF-03` | FerrousLLM (`v0.3.1` ref) | Kernel Dispatch / Graphs | Indirect-control CUDA Graph MoE (`MoeIndirectCtrl`) | Prototype for `#34` error-910 |
| `CF-04` | Keyhole | Hetero CPU/GPU + Streaming | 3-tier VRAM/locked-RAM/NVMe + Vulkan events zero-PCIe CPU | Inform cross-vendor roadmap |
| `CF-05` | RustingStrata | MoE + KV Quant | NVRTC CUDA/Vulkan adaptive MoE + `--kv-host` / `--kv q5` | Concept only (`NON_OSI_LICENSE`!) |
| `CF-06` | inkling-ios | Streaming / Mobile MoE | Pinned hot experts in RAM + cold flash streaming | Track for edge/UMA `#71` |
| `CF-07` | clumsy-tensor | Kernel Dispatch / Hetero | Single-source Rust → PTX/HIP/SPIR-V + explicit device ownership | Monitor only (alpha/nightly) |
| `CF-08` | Burn | Kernel Dispatch | CubeCL multi-backend JIT fusion + runtime `Device` API | Monitor API ergonomics only |
| `CF-09` | llama.cpp (`b13698+`) | MoE Residency / Streaming | `--moe-cache-fit`, `moe-cache-tune.py`, `#35518` skip mmap prefetch | Parity benchmark target (`nootxlm`) |
| `CF-10` | ik_llama.cpp | MoE / Quant / Spec | Custom IQ quants, MLA, `-rtr` caveat, MTP/DFlash | Matched CPU/CUDA benchmark ref |
| `CF-11` | KTransformers | Hetero CPU/GPU MoE | GPU attention + Intel AMX/AVX-512 CPU MoE execution | Concept for server/AVX-512 hosts |
| `CF-12` | PowerInfer / PowerInfer-2 | Hetero / Sparse | Hot/cold neuron split + `SmallThinker` sparse MoE | Exclude offline format (`PI-2` unavail.) |
| `CF-13` | vLLM (`v0.36.0`) | MoE / Adaptive / KV | EPLB slot tiers + `--cpu-offload-gb` + PagedAttention + MTP | Server parity & `#30` blk-tbl ref |
| `CF-14` | SGLang (`v1.x`) | KV / Streaming / Prefix | RadixAttention + HiCache L1/L2/L3 + DeepEP MoE | Align with Zwaan radix trie + `#30` |
| `CF-15` | FlashInfer (`v0.7.8`) | Kernel Dispatch / KV | Autotuner v2 persistent cache + Paged/Ragged KV | Adapt persistent tuning cache idea |
| `CF-16` | TensorRT-LLM (`v1.x`) | KV / Spec / MoE | KV Manager V2 + Connector API + NVLink EP | Defer (server/proprietary SDK) |
| `CF-17` | ExLlamaV3 (`v1.7.0`) | KV Quant / Weights | 2–8 bit KV quant (Q4/Q8) + EXL3 trellis + MoE offload | Evaluate asymmetric KV quant (`#30`) |
| `CF-18` | MLX (`mlx-lm`) | KV Compress / UMA | `QuantizedKVCache`, rotating cache, KVSplit precision | Evaluate K-vs-V split precision |
| `CF-19` | MLC-LLM | Cross-Platform / KV | Apache TVM compiled `PagedKVCache` (Vulkan/Metal/WebGPU) | Reference for non-CUDA `#30` |
| `CF-20` | Candle & mistral.rs | Rust Serving / Low-VRAM | ISQ on-the-fly quantization + PagedAttention in Rust | Track zero-prep UX (no dep) |
| `CF-21` | Mooncake (`v0.3.x`) | Streaming / KV | Disaggregated PD `TransferEngine` (`TENT`) + POSIX shm Store | Defer (multi-node scope) |
| `CF-22` | AirLLM | Low-VRAM / Streaming | Single-layer `mmap` disk streaming (`<4 GB` dense claim) | Extreme baseline bound only |

---

## `CF-01` — FerrousLLM `v0.4.0/v0.4.1`: Linux `O_DIRECT` Unbuffered Tiering & Architecture Expansion
1. **Source URL:** https://github.com/rohitrppatil9188/ferrous-llm (delta vs `z5-competitive-architecture-study.md` `#72`)
2. **Commit SHA / version:** `v0.4.1` (SHA `UNPINNED_FROM_SEARCH`); prior Z5 audit pinned `e0fa06ac77e11f03ab16c3b9030ef09276437fcc` (`v0.3.1`).
3. **Relevant source files:** `src/tiered.rs` (Z5-verified for Win32 `FILE_FLAG_NO_BUFFERING`); `v0.4.1` Linux `O_DIRECT` / PR `#1` (`@delandtj`) diff `NOT_INSPECTED`.
4. **Algorithm explanation:** Extends unbuffered Direct I/O from Win32 to Linux `O_DIRECT` + `mmap`/`munmap` + auto `nvcc` discovery, bypassing OS page cache so 25–51 GB models avoid host RAM exhaustion. Expands to 13 model families (Gemma 2/3, Phi-3/4, Qwen 3.5/3.8 SiLU GDN NormGate, DeepSeek-V2/V3/Moonlight MLA + 3-Tier MoE) and 23 GGML quant formats (adds `IQ1_S..IQ4_XS`, `IQ4_NL`, `Q4_1`, `Q5_1`).
5. **Hardware requirements:** Linux or Windows `x86-64`, NVIDIA GPU (`sm_75+` PTX default), NVMe SSD when `model > RAM`.
6. **Published measurement conditions:** `UNVERIFIED_EXTERNAL_CLAIM` — `38.8–40.9 T/s` on 25 GB `Qwen3-30B Q6_K`, RTX 4070 Linux laptop; claims `1.7×–2.8×` vs Ollama and `2.3×–3.3×` vs auto-fit `llama.cpp`. Raw `v0.4.1` logs not locally verified.
7. **Limitations:** Custom PTX runtime outside `libggml` with `--use_fast_math`; unverified whether `v0.3.1` defects (`max_ctx.min(2048)` clamp, non-decaying LFU, missing `CudaContext::Drop`, zero `compute-sanitizer` docs) were resolved in `v0.4.1`.
8. **License considerations:** `Apache-2.0` (no `NOTICE` file observed in `e0fa06ac`; re-verify `v0.4.1` root before any study of files). Clean-room concept only.
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_ple_io.cpp` & `engine/src/zwaan_ple_io_platform.cpp` **already implement** Linux `O_DIRECT` + `POSIX_FADV_DONTNEED`, macOS `F_NOCACHE`, and Win32 `CreateFileW` + `FILE_FLAG_OVERLAPPED` — currently scoped to PLE tables, while `engine/src/zwaan_weight_loader.cpp` uses `mmap` or `pread` for regular/MoE weights.
10. **Potential integration cost:** Medium — generalize Zwaan's existing `zwaan_ple_io_platform.cpp` helper to cold MoE shards; probe Linux btrfs CoW/`compress=zstd` `O_DIRECT` alignment/fallback.
11. **Expected bottleneck impact:** High when `model_bytes > avail_ram_bytes` (e.g., `Qwen4-35B` 31.6 GiB on 32 GiB RAM); prevents page-cache thrashing and swap storms. Near-zero when RAM-resident.
12. **Reproduction plan:** Pin exact FerrousLLM `v0.4.1` SHA, inspect `Drop`/`O_DIRECT` safety first, then run 6 alternating `Z,R,Z,R,Z,R` sessions under `nootxlm` protocol (`docs/benchmarks/nootxlm-matched-comparison-protocol.md`) with identical GGUF SHA-256, serialized prompt IDs, cold (dropped page cache) vs warm split, RSS/PSS & `nvidia-smi` clock telemetry.

## `CF-02` — FerrousLLM (`e0fa06ac`): Zero-Eviction `shadow_scratch` Prefetch Staging
1. **Source URL:** https://github.com/rohitrppatil9188/ferrous-llm
2. **Commit SHA / version:** `e0fa06ac77e11f03ab16c3b9030ef09276437fcc` (`v0.3.1`, inspected in Z5).
3. **Relevant source files:** `src/tiered.rs:649-723`, `src/qwen4.rs:1096,1390-1487` (verified via Z5 audit).
4. **Algorithm explanation:** Speculative cross-layer expert prefetches land in dedicated `shadow_scratch` slots instead of live cache slots; an expert is committed into the live Tier-0 hot cache only upon confirmed router hit, so mispredictions cause zero eviction of warm experts. Gated on `residency < 0.55`.
5. **Hardware requirements:** Discrete GPU with small spare VRAM for 1–2 scratch expert slots + async transfer stream.
6. **Published measurement conditions:** Isolated `shadow_scratch` ablation not published separately (`UNVERIFIED_EXTERNAL_CLAIM` inside aggregate Windows V2 `i5-11260H` / RTX 3050 4 GiB runs).
7. **Limitations:** Uses spare VRAM that could otherwise hold live hot experts on 4 GB cards; must be sized and budget-gated explicitly (`<=` idle slack).
8. **License considerations:** `Apache-2.0` (clean-room concept; zero code copied).
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_expert_cache.cpp` & `engine/src/zwaan_expert_cache_lfu.cpp` implement decayed LFU + `lfu_hysteresis` + background promoter with explicit `Evicting -> Promoting -> Ready` state machine, without separate scratch slots for speculative prefetch.
10. **Potential integration cost:** Low–Medium (~100–200 LOC inside `zwaan_expert_cache*`, preserving 47-symbol ABI).
11. **Expected bottleneck impact:** Medium on RAM→VRAM / NVMe→VRAM MoE decode where speculative mispredictions otherwise thrash hot cache slots.
12. **Reproduction plan:** A/B test `scratch_slots=0` vs `scratch_slots=K` on `Qwen4-35B` / `Gemma4-26B` with `nootxlm` protocol and disjoint prompt SHA-256 digests (`BENNY-9.3`); log hit rate, wasted prefetch bytes, eviction count, and steady decode `tok/s`.

## `CF-03` — FerrousLLM (`e0fa06ac`): Indirect-Control CUDA Graph MoE Dispatch
1. **Source URL:** https://github.com/rohitrppatil9188/ferrous-llm
2. **Commit SHA / version:** `e0fa06ac77e11f03ab16c3b9030ef09276437fcc` (`v0.3.1`, inspected in Z5).
3. **Relevant source files:** `src/qwen4.rs:485,1339-1375,1768-1799`, `kernels/quant_gemv.cu:2788-3485` (verified via Z5 audit).
4. **Algorithm explanation:** Captures fixed-capacity CUDA Graphs (`max_jobs ∈ {4,8,16}`) whose kernels read active expert weight pointers and token indices indirectly from a ping-pong `MappedPinnedBuf` (`MoeIndirectCtrl`), avoiding graph re-capture or `cudaGraphExecUpdate` when routed expert IDs change every token.
5. **Hardware requirements:** NVIDIA CUDA (`sm_75+`) with mapped pinned host memory and strict host Release fence before `cuGraphLaunch`.
6. **Published measurement conditions:** Isolated graph gain not published separately (`UNVERIFIED_EXTERNAL_CLAIM`, Windows WDDM RTX 3050 4 GiB where launch overhead is higher than Linux CUDA).
7. **Limitations:** WAR hazard if ping-pong slot is overwritten before GPU finishes; requires fixed worst-case `max_jobs` launch grid; needs `compute-sanitizer racecheck/memcheck`.
8. **License considerations:** `Apache-2.0` (clean-room concept; zero code copied; GGML patch prohibited on `1579b02`).
9. **Existing Zwaan equivalent (`6c909ff7`):** Issue `#34` measured `GGML_CUDA_DISABLE_GRAPHS=1` = `-7.9%..-8.1%` decode on RTX 3050 Ti `Qwen3.5-0.8B`, and observed recoverable `cudaErrorGraphExecUpdateFailure (910)` re-instantiations in `libggml-cuda.so` (`ggml-cuda.cu:3296-3306`). `engine/src/zwaan_qwen2_create.cpp:672-675` & `engine/src/zwaan_qwen2_graph.cpp:152-177` **already implement** 256×64B LRU `graph_meta_buf_` shape buckets; what remains missing is **indirect-control** MoE expert-pointer dispatch.
10. **Potential integration cost:** Medium–High — must stay zero-patch on `libggml` `1579b02` (either graph-bucketed dispatch wrapper in `engine/src/` or research-branch prototype).
11. **Expected bottleneck impact:** Medium–High on launch-bound GPU-resident / split-tier decode and continuous batching (`#34`). Low on pure CPU-bound DDR4 MoE decode.
12. **Reproduction plan:** Prototype on isolated research branch; measure error-910 count, graph capture ms, ITL `p50/p95/p99`, and `compute-sanitizer --tool memcheck,racecheck` across 6 alternating trials vs `6c909ff7`.

## `CF-04` — Keyhole: 3-Tier VRAM / Locked-RAM / NVMe MoE with Vulkan Events
1. **Source URL:** https://github.com/iTroy0/Keyhole
2. **Commit SHA / version:** `UNPINNED_FROM_SEARCH`
3. **Relevant source files:** `README.md`, `LICENSE`, `NOTICE`, `limits.md` cited via search; source files `NOT_INSPECTED`.
4. **Algorithm explanation:** Keeps attention + top hot experts in VRAM, remaining experts in OS-locked RAM computed **in-place on CPU AVX-512/AVX2** (**zero PCIe crossing**), and overflow experts streamed on-demand from NVMe. GPU Vulkan shaders and CPU threads overlap via **Vulkan events** during submitted command buffers. Supports `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`.
5. **Hardware requirements:** Reference: AMD Radeon RX 7900 GRE (16 GB), Ryzen 7 7800X3D (AVX-512), 32 GB DDR5, fast NVMe; preview Linux on RX 9070 XT / Radeon 890M. Other GPUs/RAM unverified.
6. **Published measurement conditions:** `UNVERIFIED_EXTERNAL_CLAIM` — claims 4×–12× vs `llama.cpp`, `250–270 tok/s` `Qwen4-35B-A3B`, `>1,400 tok/s` 100K prefill, `~1e-9` gate KL on reference 16 GB AMD PC.
7. **Limitations:** Single request at a time; NVMe file fragmentation slows streaming; `>131K` ctx switches keys to 16-bit (output drift); Linux is preview-only.
8. **License considerations:** `Apache-2.0` code; **`NOTICE` flags `CC BY-SA` WikiText-2 text fixture** — never copy fixtures. Clean-room design study only.
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_moe_split_hybrid.cpp` & `zwaan_moe_split_exec.cpp` already execute hot VRAM + in-place CPU experts concurrently on CUDA; lacks Vulkan event-sync hybrid backend and NVMe cold-expert tier.
10. **Potential integration cost:** High for Vulkan backend port (defer behind Z10-B CUDA/CPU); Low for adopting locked-RAM accounting check concepts.
11. **Expected bottleneck impact:** High for future cross-vendor AMD/Intel consumer GPUs (`libggml-vulkan`); neutral on CUDA RTX 3050 Ti where split-tier already exists.
12. **Reproduction plan:** Run Linux preview binary (if compatible GPU available; currently no AMD 16 GB host in Zwaan lab → mark `NOT_RUN`) under `nootxlm` protocol with matched GGUF SHA-256 and exact `Qwen4-35B-A3B` prompt IDs.

## `CF-05` — RustingStrata: NVRTC CUDA/Vulkan Hybrid MoE & `--kv q5` / `--kv-host`
1. **Source URL:** https://github.com/RustingStudio/RustingStrata
2. **Commit SHA / version:** `v1.8.6`–`v1.8.9` cited (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** `docs/MODELS.md`, `docs/USAGE.md`, `docs/BENCHMARKS.md` cited via search; `src/` `NOT_INSPECTED`.
4. **Algorithm explanation:** Pure Rust (`2024` edition, zero C++/`ggml`), compiles CUDA kernels at runtime via NVRTC (`cudarc`) plus Vulkan backend. Dynamically adapts VRAM vs CPU expert placement from live routing patterns; offers `--kv-host` / `STRATA_KV_HOST`, `--kv q5` KV quantization (`v1.8.6`), MTP draft heads, and batched OpenAI/Anthropic API server.
5. **Hardware requirements:** Reference RTX 3060 12 GB + Ryzen 5 7600X + 32 GB RAM; CUDA or Vulkan GPU.
6. **Published measurement conditions:** `UNVERIFIED_EXTERNAL_CLAIM` — `~113 tok/s` vs `~66.5 tok/s` `llama.cpp` on `Qwen3.6-35B-A3B` decode (`RTX 3060 12 GB`); short-prompt prefill noted as trailing some alternatives.
7. **Limitations:** Non-OSI custom license; runtime NVRTC compilation adds cold-start dependency on driver NVRTC libs; live expert migration introduces non-determinism across runs.
8. **License considerations:** **`RustingStrata License 1.0` (`NON_OSI_LICENSE`)** — permits commercial apps/APIs using it, **forbids selling/renting/licensing the engine itself as a substitute**, mandates `"Uses RustingStrata by Vasyl Trefilov"` attribution. **STRICTLY NO code copying or integration into Zwaan.** Black-box reference only.
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_expert_cache_lfu.cpp` (live decayed-LFU promotion), `engine/src/zwaan_paged_kv_migrate.cpp` (host↔GPU KV migration), `engine/src/zwaan_kv_cache.cpp` (`F16`/`Q8_0` KV). Missing `Q5`/asymmetric KV & MTP.
10. **Potential integration cost:** N/A for code reuse (prohibited). High-level concept (`--kv q5` / live KV offload) evaluated independently via `libggml` in `CF-17`/`CF-18`.
11. **Expected bottleneck impact:** Low–Medium via clean-room KV quantization freeing 4 GB VRAM slots; live adaptation already exists in Zwaan.
12. **Reproduction plan:** Black-box Linux binary comparison only (`nootxlm` protocol, matched GGUF SHA-256, `RTX 3050 Ti 4 GB` vs `RTX 3060 12 GB` clearly disclosed); verify license terms before redistributing any benchmark bundle.

## `CF-06` — inkling-ios: Pinned-RAM Hot Experts + Cold Flash Streaming on Mobile
1. **Source URL:** https://github.com/kevindechang/inkling-ios
2. **Commit SHA / version:** `UNPINNED_FROM_SEARCH`
3. **Relevant source files:** `README.md` cited via search; patched `llama.cpp` files `NOT_INSPECTED`.
4. **Algorithm explanation:** Patches `llama.cpp` to run 26B MoE CPU-only on iOS by pinning hot experts in RAM and streaming cold experts on demand from mobile flash storage, plus README-cited "1-pass top-4 distillation" memory reduction.
5. **Hardware requirements:** Apple iPhone 15 Pro (`~4.3 GB` RAM budget, NVMe-class mobile flash).
6. **Published measurement conditions:** `UNVERIFIED_EXTERNAL_CLAIM` — `~22.5 tok/s` median decode, `~4.3 GB` peak RAM on iPhone 15 Pro (thermal throttle window & prompt details unspecified).
7. **Limitations:** Direct `llama.cpp` patch fork (violates Zwaan zero-patch rule); flash endurance/amplification & sustained thermal limits not published; model weights subject to separate Model AUP.
8. **License considerations:** `Apache-2.0` (engine repo); separate Model AUP for weights. Clean-room concept only.
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_ple_io_platform.cpp` (`F_NOCACHE` macOS + `pread`); no mobile/iOS flash-backed expert streaming (`#71` macOS UMA pending physical host).
10. **Potential integration cost:** High (mobile packaging + flash wear guards); defer behind desktop/server Z10-B.
11. **Expected bottleneck impact:** High only for `<6 GB` RAM edge/mobile devices where model weights cannot fit in host RAM.
12. **Reproduction plan:** `NOT_RUN` (no iOS device in Zwaan hardware pool); if pursued post-Z10-B, measure cold/warm sustained 10-minute loop + flash bytes read + thermal clock decay.

## `CF-07` — clumsy-tensor: Single-Source Rust Kernels & Explicit Device Ownership
1. **Source URL:** https://github.com/Wireless4024/clumsy-tensor
2. **Commit SHA / version:** `v0.1.0` alpha (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** `NOTICE.md`, `Cargo.toml`, `clumsy-inference` cited via search; source `NOT_INSPECTED`.
4. **Algorithm explanation:** Compiles one Rust kernel source to CPU (incl. `BigDecimal`), NVIDIA PTX via `rustc`/LLVM (bypassing CUDA SDK), AMD HIP, and experimental SPIR-V/WGSL/WGPU/Vulkan. Encodes explicit per-tensor device placement with automatic async cross-device transfers inside Rust futures.
5. **Hardware requirements:** Nightly Rust + `llvm-tools`; CUDA/HIP/Vulkan GPU optional.
6. **Published measurement conditions:** None comparable (`v0.1.0` alpha; no matched LLM decode/prefill benchmark published).
7. **Limitations:** Alpha; complex MoE routing deferred; nightly compiler fragility; largely AI-agent-authored code needing full human audit; cannot replace mature `libggml` K-quant/I-quant kernels.
8. **License considerations:** `MIT OR Apache-2.0`; `NOTICE.md` documents adapted PyTorch/ATen/FA2/GGML portions retaining original terms. Do not adopt as dependency.
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/include_internal/zwaan_backend.h` & `engine/src/zwaan_buffer_pool.cpp` manage explicit device residency via `libggml` backends.
10. **Potential integration cost:** Very High (would rewrite substrate); **Rejected**.
11. **Expected bottleneck impact:** None for Z10-B; concept-watch only for future type-safe multi-device ownership.
12. **Reproduction plan:** `NOT_PLANNED` (alpha, no MoE offload parity).

## `CF-08` — Burn: CubeCL Multi-Backend JIT Fusion & Runtime `Device` API
1. **Source URL:** https://github.com/tracel-ai/burn
2. **Commit SHA / version:** `v0.22.1` / `v0.22.x` (`UNPINNED_FROM_SEARCH`; `burn-lm` archived late 2026).
3. **Relevant source files:** `burn-cubecl`, `burn-flex`, `burn-store`, `burn-onnx` cited via search; source `NOT_INSPECTED`.
4. **Algorithm explanation:** Rust DL framework using **CubeCL** to JIT-compile and automatically fuse tensor kernels across CUDA, ROCm, Metal, Vulkan, WebGPU, and CPU LLVM. `v0.21/0.22` removed backend generic type parameters in favor of runtime-selected `Device` values.
5. **Hardware requirements:** Cross-vendor GPU/CPU/Wasm.
6. **Published measurement conditions:** General DL microbenchmarks only; no matched low-VRAM GGUF MoE offload comparison published.
7. **Limitations:** Training-and-inference DL framework, not a specialized GGUF MoE offloading engine; `burn-lm` archived; JIT compile cold-start latency.
8. **License considerations:** `MIT OR Apache-2.0`. Concept-only (no new dependency).
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/cmake/ggml_substrate/` + `rust/crates/zwaan-core/src/hw_discovery/providers.rs` provide runtime backend discovery without Rust generic bloat.
10. **Potential integration cost:** Very High to adopt CubeCL; **Rejected** as substrate.
11. **Expected bottleneck impact:** Low for Z10-B (GGML already handles multi-vendor dispatch and fusion).
12. **Reproduction plan:** `NOT_PLANNED` unless cross-vendor GGUF MoE benchmark parity emerges post-`burn-lm` archival.

## `CF-09` — llama.cpp (`b13698`/`b13708`): `--moe-cache-fit` & `#35518` Skip Prefetch
1. **Source URL:** https://github.com/ggml-org/llama.cpp
2. **Commit SHA / version:** Zwaan pin `1579b02545274244eb159d204218d8dfab37baf0`; Z5 `de66854b32405bd7a174e32a4b7f6782cc960ed9`; Dec 2026 `b13698`/`b13708` (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** `common/arg.cpp` (`1579b02` verified in Z5), `scripts/moe-cache-tune.py`, `#35518`, `fattn-dpas` (cited via search; `b13698`/`b13708` `NOT_INSPECTED`).
4. **Algorithm explanation:** `--moe-cache-fit` carves remaining free VRAM after base weights/KV into a dynamic MoE expert cache; `#35518` skips whole-file startup `mmap` prefetch when `-cmoe`/`-ncmoe`/`-ot` places experts on host, avoiding cold page-table faults. `b13708` adds SYCL Intel Xe2 `fattn-dpas` F16/Q8_0 decode paths.
5. **Hardware requirements:** Cross-vendor (CPU/CUDA/ROCm/Vulkan/Metal/SYCL).
6. **Published measurement conditions:** Upstream PRs vary; `#35`/`#36` inherited `ggml-cuda` defects remain unfixed in `1579b02` (`repro_ggml_fattn_row_offset.cpp`, `repro_ggml_mmq_initcheck.cpp`).
7. **Limitations:** Virtual cell shifting instead of true multi-seq non-contiguous block-table PagedAttention; `#35` FP16 `VKQ_C` drift & `#36` `MMQ` initcheck uninitialized reads.
8. **License considerations:** `MIT` (already Zwaan's pinned compute substrate `libggml` `1579b02`: unpatched on CUDA & local Z6–Z7 builds; CPU CI/release workflows + `scripts/build_backend.sh:162` apply `engine/patches/ggml-cpu-q40-repack-pr33386.patch`).
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_expert_cache.cpp` + `rust/crates/zwaan-core/src/planner/adaptive.rs` (auto-sized arena + checked VRAM budget) + `engine/src/zwaan_weight_loader.cpp` (selective `pread`/PLE bypass).
10. **Potential integration cost:** Low for evaluating `#35518`-style skip-prefetch behavior inside Zwaan's own `zwaan_weight_loader.cpp`; **do not** bump/patch `libggml` `1579b02` without explicit approval.
11. **Expected bottleneck impact:** Medium startup TTFT & RSS spike reduction on cold MoE loads (`Qwen4-35B` 31.6 GiB).
12. **Reproduction plan:** Compile `b13708` as separate oracle only; run 6 alternating `Z,R,Z,R,Z,R` `nootxlm` sessions vs `6c909ff7` with cold page-cache drop, identical GGUF SHA-256, and report load time, peak RSS, decode `tok/s`, and logit parity.

## `CF-10` — ik_llama.cpp: Custom IQ Quants, MLA, MTP & `-rtr` CUDA Trap
1. **Source URL:** https://github.com/ikawrakow/ik_llama.cpp
2. **Commit SHA / version:** Rolling fork (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** Fork source `NOT_INSPECTED` (documented flags `-rtr`, IQ/MLA/MTP/DFlash verified via search).
4. **Algorithm explanation:** High-performance fork emphasizing CPU AVX2/NEON and CUDA kernels, custom `IQ2_K`/`IQ3_K`/`IQ4_K`/`IQ5_K` trellis/importance-matrix quants, MLA, Tensor Parallelism, MTP, and DFlash speculative decoding. Warns `-rtr` (row-interleaved repack) forces CPU fallback for K-quants lacking CUDA row-interleaved kernels.
5. **Hardware requirements:** x86 AVX2 / ARM NEON CPU + optional NVIDIA CUDA (Vulkan/Metal/ROCm secondary).
6. **Published measurement conditions:** Cited in `project-zero-cpu-inference.md:25` (`smollm2-1.7b-q4km`, 4 threads: `21.87 tok/s` vs `llama.cpp` `17.13 tok/s`; `UNVERIFIED_EXTERNAL_CLAIM` on Zwaan hardware).
7. **Limitations:** Diverged from upstream `llama.cpp`; limited Vulkan/Metal/ROCm support; sparse binary releases; `-rtr` misconfiguration causes silent CPU bottleneck.
8. **License considerations:** `MIT` (do not fork/replace Zwaan's pinned `1579b02` substrate).
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_repack_loader.cpp` + `libggml-cpu` `1579b02` (explicitly guards `CPU_REPACK` buffers away from CUDA DMA in `zwaan_expert_cache.cpp:8`).
10. **Potential integration cost:** High to port custom IQ formats (breaks mainline GGUF interop); Low to adopt as external CPU/CUDA benchmark baseline.
11. **Expected bottleneck impact:** Potential `+10–25%` CPU-only Q4/IQ decode (`INFERRED` from PZ sweep); verify before considering any upstream GGML PR.
12. **Reproduction plan:** Build `ik_llama.cpp` externally; run matched `nootxlm` ABBA comparison (`qwen2.5-0.5b-q4_k_m` & `smollm2-1.7b-q4_k_m`, 4 threads, identical KV dtype & PPL gate `<=0.1%`).

## `CF-11` — KTransformers (`v0.7.2`): Heterogeneous GPU Attention + Intel AMX/AVX-512 MoE
1. **Source URL:** https://github.com/kvcache-ai/ktransformers
2. **Commit SHA / version:** `v0.7.2` (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** `NOT_INSPECTED`.
4. **Algorithm explanation:** Keeps attention/shared layers (and hot weights) on GPU via CUDA/SGLang while executing offloaded MoE experts in host RAM using specialized **Intel AMX** / AVX-512 CPU kernels. `v0.7.2` adds native FP8 LoRA and expanded AVX-512 support.
5. **Hardware requirements:** Server/workstation CPU with Intel AMX (Sapphire Rapids+) or AVX-512, large multi-channel DDR5, NVIDIA GPU (24 GB+ typical).
6. **Published measurement conditions:** DeepSeek-V3/R1 / Qwen MoE workstation claims (`UNVERIFIED_EXTERNAL_CLAIM`; requires 100–512 GB host RAM).
7. **Limitations:** Python/PyTorch/SGLang runtime dependency; Intel AMX unavailable on consumer CPUs like `i5-11300H` (AVX-512 VNNI only); high host RAM floor.
8. **License considerations:** `Apache-2.0` (clean-room kernel/placement concept only; no Python/SGLang dep).
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_moe_split_exec.cpp`, `zwaan_moe_split_hybrid.cpp`, `engine/src/zwaan_cpu_isa.cpp` (`SIGILL`-safe AVX-512/VNNI detection, zero Python).
10. **Potential integration cost:** High for AMX kernel backend (only justified via upstream `ggml-cpu` on AMX server hosts).
11. **Expected bottleneck impact:** High only on AMX-capable Xeon servers; zero on `i5-11300H` / Ryzen consumer laptops.
12. **Reproduction plan:** `NOT_RUN` (no AMX host in Zwaan lab). Defer to external server validation (`#42`-class hardware gate).

## `CF-12` — PowerInfer / PowerInfer-2 / SmallThinker: Activation-Sparse Neuron Split
1. **Source URL:** https://github.com/SJTU-IPADS/PowerInfer · https://github.com/Tiiny-AI/PowerInfer · https://github.com/SJTU-IPADS/SmallThinker
2. **Commit SHA / version:** `UNPINNED_FROM_SEARCH` (`PowerInfer-2` standalone mobile NPU/flash engine: **`SOURCE_UNAVAILABLE`**).
3. **Relevant source files:** `NOT_INSPECTED`.
4. **Algorithm explanation:** Exploits power-law activation sparsity (ReLU/TurboSparse/SmallThinker) via offline-profiled predictor networks placing hot neurons on GPU and cold neurons on CPU. PowerInfer-2 paper (arXiv:2406.06282) extends this to smartphone NPU + flash neuron clusters.
5. **Hardware requirements:** Consumer GPU + RAM (PowerInfer); Snapdragon/mobile NPU + UFS flash (PowerInfer-2 paper).
6. **Published measurement conditions:** Academic paper claims (`UNVERIFIED_EXTERNAL_CLAIM`, specialized sparsified models like TurboSparse-Mixtral-47B / SmallThinker-21B-A3B).
7. **Limitations:** Offline profiling format breaks zero-prep GGUF UX; standard SiLU/SwiGLU dense LLMs lack ReLU-level neuron sparsity; PowerInfer-2 mobile code unavailable publicly.
8. **License considerations:** **`MIT`** for `SJTU-IPADS/PowerInfer` & `Tiiny-AI/PowerInfer` (corrects earlier `cross-engine-research-matrix.md:145` "Apache-2.0" label); `Apache-2.0` for `SmallThinker`; `CC BY 4.0` for PowerInfer-2 paper.
9. **Existing Zwaan equivalent (`6c909ff7`):** Online MoE expert-level residency (`zwaan_expert_cache_lfu.cpp`) handles standard unmodified SwiGLU/SiLU GGUF MoE models without offline profiling.
10. **Potential integration cost:** Excluded — incompatible with zero-prep unmodified GGUF UX.
11. **Expected bottleneck impact:** N/A for general GGUF models; only relevant if Zwaan later targets SmallThinker-class sparse models.
12. **Reproduction plan:** `NOT_PLANNED` (`SOURCE_UNAVAILABLE` for PowerInfer-2; offline format excluded for PowerInfer).

## `CF-13` — vLLM (`v0.36.0`): EPLB Expert Slot Tiers, `--cpu-offload-gb` & MTP
1. **Source URL:** https://github.com/vllm-project/vllm
2. **Commit SHA / version:** Z5 `af29fcd74e3b5c26696e243227f9719f06afd4a1`; Dec 2026 `v0.36.0` (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** EPLB RFC / offload connectors cited via Z5 & search; `v0.36.0` `NOT_INSPECTED`.
4. **Algorithm explanation:** Combines continuous batching, PagedAttention (FP8 KV via FA4 on Hopper), `--cpu-offload-gb` / UVA offloading, **EPLB** expert-load-balanced slot tiers across HBM/host, KV offload connectors, and native speculative decoding (n-gram, EAGLE, DFlash, MTP).
5. **Hardware requirements:** Server GPUs (Hopper/Ampere/Blackwell/ROCm/XPU); heavy Python/PyTorch stack.
6. **Published measurement conditions:** Datacenter serving throughput claims (`UNVERIFIED_EXTERNAL_CLAIM` on consumer hardware).
7. **Limitations:** Unsuitable for 4 GB VRAM single-user local runtime (Python overhead, HBM assumptions).
8. **License considerations:** `Apache-2.0` (clean-room algorithm concepts only; zero Python dep).
9. **Existing Zwaan equivalent (`6c909ff7`):** `rust/crates/zwaan-core/src/scheduler/` (admission/preemption/prefix), `engine/src/zwaan_paged_kv_*.cpp` (slab-paged KV), `zwaan_expert_cache_lfu.cpp` (expert hit tracking). No MTP (`#44`) or true block-table FA (`#30`).
10. **Potential integration cost:** Medium for clean-room block-table KV (`#30`) and EPLB-style load balancing metrics inside `zwaan_routing_trace.h`.
11. **Expected bottleneck impact:** High for concurrent serving (`n_seq >= 4`) and multi-GPU EP (future); Low for `n_seq=1` 4 GB decode.
12. **Reproduction plan:** Server-tier (`24 GB+` / L4 / A100) `nootxlm` serving comparison once `#30` lands; mark `NOT_RUN` on 4 GB laptop.

## `CF-14` — SGLang (`v1.x`): RadixAttention + HiCache L1/L2/L3 + DeepEP
1. **Source URL:** https://github.com/sgl-project/sglang
2. **Commit SHA / version:** Z5 `31290385b618978407e15314042cbe9cf40af727`; `v1.0` / `1.x` (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** HiCache/RadixAttention docs & DeepEP refs (`NOT_INSPECTED` at `v1.x`).
4. **Algorithm explanation:** Organizes KV prefixes in a compressed radix tree (**RadixAttention**) and extends it across HBM → host DRAM → external stores (3FS, Mooncake, local files, NIXL) via **HiCache**, plus DeepEP/ElasticBuffer all-to-all for multi-GPU MoE.
5. **Hardware requirements:** Server GPUs (CUDA/ROCm); high DRAM/NVMe/RDMA for HiCache L2/L3.
6. **Published measurement conditions:** Multi-turn/agentic TTFT server claims (`UNVERIFIED_EXTERNAL_CLAIM`).
7. **Limitations:** Python/server runtime; HiCache L3 assumes fast NVMe/network fabrics; hybrid DeltaNet/Mamba requires recurrent checkpoints at radix edges.
8. **License considerations:** `Apache-2.0` (clean-room algorithm concept only).
9. **Existing Zwaan equivalent (`6c909ff7`):** `rust/crates/zwaan-core/src/scheduler/prefix_cache/trie.rs` (compressed radix trie) + `engine/src/zwaan_recurrent_checkpoint.cpp` (hybrid recurrent snapshots) + `engine/src/zwaan_paged_kv_migrate.cpp` (GPU↔Host migration). Missing L3 disk KV spillover.
10. **Potential integration cost:** Low–Medium to attach optional L3 SSD KV spillover behind `zwaan_ple_io` (`#30`/`#39`).
11. **Expected bottleneck impact:** High on multi-turn agentic TTFT when shared prefixes exceed RAM/VRAM (`2K–64K` suite `#39`).
12. **Reproduction plan:** Execute `#39` `2K/8K/16K/32K/64K` state-reuse benchmark (`8%` realistic vs `100%` best-case hit rate) comparing Zwaan trie+migration vs cold recompute.

## `CF-15` — FlashInfer (`v0.7.8`): Autotuner v2 Persistent Dispatch Cache & Paged/Ragged KV
1. **Source URL:** https://github.com/flashinfer-ai/flashinfer
2. **Commit SHA / version:** Z5 `7bfe2eb0c69a13f344ca093da7d30a0cf3d8c74`; `v0.7.8` (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** Autotuner v2 / `flashinfer.moe_ep` docs cited via search; `v0.7.8` tree `NOT_INSPECTED`.
4. **Algorithm explanation:** Provides paged/ragged KV attention kernels (incl. FP8/NVFP4/MLA) and **Autotuner v2** (+ `FlashInfer-Bench`), a persistent hardware-keyed tuning cache picking the fastest backend tactic (FA/CUTLASS/cuDNN/CuTe DSL) per device & shape.
5. **Hardware requirements:** NVIDIA SM80–SM107 (heavy Blackwell/Rubin optimization skew).
6. **Published measurement conditions:** Datacenter H100/B200 microbenchmarks (`UNVERIFIED_EXTERNAL_CLAIM`).
7. **Limitations:** Python/CUDA JIT build overhead; limited SM75 value; does not consume GGUF block-quants directly (`Q4_K`/`Q8_0`).
8. **License considerations:** `Apache-2.0` (clean-room concept for persistent dispatch cache; optional future SM90+ P2 adapter only).
9. **Existing Zwaan equivalent (`6c909ff7`):** `rust/crates/zwaan-core/src/calibration.rs` + `p3_profiles.rs` + `zwaan_qwen2_graph.cpp` (`AttentionDispatchKey` design in `cross-engine-research-matrix.md`); lacks unified persistent tactic cache keyed by `(hw_fingerprint, shape)`.
10. **Potential integration cost:** Low (~150–250 LOC Rust/TOML cache in `zwaan-core`) with version+SHA invalidation.
11. **Expected bottleneck impact:** Low–Medium (avoids startup reprobing and suboptimal static `poll`/`p3_min_tokens`/FA picks across heterogeneous GPUs).
12. **Reproduction plan:** Benchmark cold-start probe time + selected-tactic decode/prefill delta against static defaults on `i5-11300H`/`RTX 3050 Ti` and external SM75/SM89 (`#42`).

## `CF-16` — TensorRT-LLM (`v1.x`): KV Cache Manager V2 & Connector API
1. **Source URL:** https://github.com/NVIDIA/TensorRT-LLM
2. **Commit SHA / version:** `v1.x` (`v1.2.0+` cited; latest SHA `UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** `NOT_INSPECTED`.
4. **Algorithm explanation:** Compiled/PyTorch NVIDIA-only serving engine featuring KV Cache Manager V2 (MLA, host offload, connector API for disaggregated serving) and one-sided NVLink AlltoAll MoE EP.
5. **Hardware requirements:** Datacenter NVIDIA GPUs + proprietary TensorRT SDK.
6. **Published measurement conditions:** Vendor datacenter benchmarks (`UNVERIFIED_EXTERNAL_CLAIM`).
7. **Limitations:** NVIDIA-only; heavy proprietary SDK dependency; not designed for 4 GB consumer laptops or zero-prep GGUF workflows.
8. **License considerations:** `Apache-2.0` core repo, **proprietary** separate terms for TensorRT SDK/binaries. Do not link.
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_paged_kv_*.cpp` + `rust/crates/zwaan-core/src/scheduler/`.
10. **Potential integration cost:** Excluded (proprietary SDK lock-in).
11. **Expected bottleneck impact:** N/A for Zwaan's portable consumer/low-VRAM mission.
12. **Reproduction plan:** `NOT_PLANNED` (out of hardware/license scope).

## `CF-17` — ExLlamaV3 (`v1.7.0`): 2–8 Bit KV Cache Quantization & EXL3 Trellis
1. **Source URL:** https://github.com/turboderp-org/exllamav3 (supersedes archived `exllamav2`)
2. **Commit SHA / version:** `v1.7.0` cited (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** `NOT_INSPECTED`.
4. **Algorithm explanation:** Introduces **EXL3** (QTIP-based trellis quantization, 2–8 bpw) with **2–8 bit KV cache quantization** (`Q4`/`Q8` granularities), pipelined prefill, speculative decoding, MoE CPU/GPU offload, and ROCm Linux support alongside CUDA.
5. **Hardware requirements:** Consumer NVIDIA CUDA or AMD ROCm Linux GPU.
6. **Published measurement conditions:** Community perplexity/tok-s tables (`UNVERIFIED_EXTERNAL_CLAIM`).
7. **Limitations:** Non-GGUF format (EXL3 requires separate conversion/weights); Python/TabbyAPI serving stack.
8. **License considerations:** `MIT` (weight format excluded; KV quant algorithmic concepts cleanly compatible).
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_kv_cache.cpp` & `zwaan_paged_kv_alloc.cpp` (`F16` / `Q8_0` KV via `libggml`; `Q4_0` experimental/unvalidated).
10. **Potential integration cost:** Low–Medium to expose/validate `Q4_0`/`Q5_0` KV arms using existing `libggml` `fattn-vec` kernels (`#30`).
11. **Expected bottleneck impact:** Medium–High on 4 GB VRAM GPUs: halving KV from `Q8_0` → `Q4_0` frees VRAM directly for extra MoE expert slots or longer context (`2K–32K`).
12. **Reproduction plan:** Controlled `F16` vs `Q8_0` vs `Q4_0` A/B on `Qwen4-35B`/`Gemma4-26B` using `nootxlm` protocol + multi-chunk perplexity gate (`<=0.1%` drift; reject implicit lossy default!).

## `CF-18` — MLX (`mlx-lm`): `QuantizedKVCache`, Rotating Cache & KVSplit Precision
1. **Source URL:** https://github.com/ml-explore/mlx-lm
2. **Commit SHA / version:** `UNPINNED_FROM_SEARCH`
3. **Relevant source files:** `QuantizedKVCache` / `mlx_lm.generate` (`--kv-bits`, `--kv-group-size`, `--quantized-kv-start`) cited via search; `NOT_INSPECTED`.
4. **Algorithm explanation:** Keeps recent prefill tokens unquantized until `--quantized-kv-start`, quantizes older KV blocks to 4/8-bit affine groups, supports rotating fixed-size KV (`--max-kv-size`), and explores **KVSplit** (asymmetric Key vs Value bit-precision because K attention dot-products are more quantization-sensitive than V).
5. **Hardware requirements:** Apple Silicon (Metal, UMA).
6. **Published measurement conditions:** Community Apple Silicon memory savings (`UNVERIFIED_EXTERNAL_CLAIM`).
7. **Limitations:** Apple-only; sliding-window/rotating layers needed patches for `to_quantized()`; server parity lagged CLI (`#1043`/`#1308`).
8. **License considerations:** `MIT` (clean-room asymmetric K/V concept only).
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_kv_cache.cpp` (`is_swa_ring_active()` ring buffer); note `atlas-eng` (`#12`) flagged `zwaan_qwen2_runner.cpp:263` disables `enable_mixed_kv_dtype` under `paged_kv` (contradicting `zwaan_qwen2_create.cpp:134-145`).
10. **Potential integration cost:** Low–Medium to test asymmetric `K=Q8_0, V=Q4_0` in `libggml` `fattn-vec` if dtype API permits without substrate patch (check `1579b02` first).
11. **Expected bottleneck impact:** Medium on long-context (`16K–32K`) constrained VRAM with better perplexity retention than symmetric `Q4_0/Q4_0`.
12. **Reproduction plan:** First check whether `libggml` `1579b02` supports distinct `K`/`V` dtypes in `ggml_flash_attn_ext`; if supported, run KLD/perplexity + VRAM/decode A/B vs `Q8_0/Q8_0` and `F16/F16`.

## `CF-19` — MLC-LLM: Apache TVM Compiled `PagedKVCache` Across Mobile/WebGPU
1. **Source URL:** https://github.com/mlc-ai/mlc-llm
2. **Commit SHA / version:** `UNPINNED_FROM_SEARCH`
3. **Relevant source files:** `NOT_INSPECTED`.
4. **Algorithm explanation:** Uses Apache TVM to ahead-of-time compile model graphs + `PagedKVCache` kernels for CUDA, ROCm, Vulkan, Metal, OpenCL (Adreno Android), and WebGPU/WASM (`web-llm`).
5. **Hardware requirements:** Cross-platform desktop, iOS, Android, and browser WebGPU.
6. **Published measurement conditions:** Vendor/paper mobile & browser benchmarks (`UNVERIFIED_EXTERNAL_CLAIM`).
7. **Limitations:** AOT compilation step breaks zero-prep arbitrary GGUF drop-in UX; heavy TVM toolchain dependency; weak huge-MoE CPU/GPU offload story.
8. **License considerations:** `Apache-2.0`.
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_paged_kv_*.cpp` + `libggml` dynamic backend plugins (zero AOT model compile).
10. **Potential integration cost:** Very High (would add TVM compiler stack); **Rejected**.
11. **Expected bottleneck impact:** N/A for Z10-B; informs clean paged KV API contracts across non-CUDA backends.
12. **Reproduction plan:** `NOT_PLANNED` (AOT format incompatible with zero-prep GGUF).

## `CF-20` — Candle & `mistral.rs`: Rust Serving with ISQ On-the-Fly Quantization
1. **Source URL:** https://github.com/huggingface/candle · https://github.com/EricLBuehler/mistral.rs
2. **Commit SHA / version:** Candle `UNPINNED_FROM_SEARCH` (crates.io); `mistral.rs` `v0.9.5` (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** `NOT_INSPECTED`.
4. **Algorithm explanation:** Candle supplies a Rust tensor/quant runtime (`GGUF`/`GPTQ`/`AWQ`, CUDA/Metal). `mistral.rs` builds a full serving stack adding **ISQ** (in-situ SafeTensors quantization on load), default PagedAttention (CUDA/Metal), block prefix caching, multimodal pipelines, and layer device-mapping.
5. **Hardware requirements:** CUDA, Metal, or CPU.
6. **Published measurement conditions:** Community Rust benchmarks (`UNVERIFIED_EXTERNAL_CLAIM`); GitHub issues note CPU-offloaded MoE speed depends heavily on RAM BW.
7. **Limitations:** Candle lacks continuous batching/PagedAttention; `mistral.rs` focuses on layer offload rather than Zwaan's per-expert decayed-LFU split-tier + `O_DIRECT` PLE.
8. **License considerations:** Candle `MIT OR Apache-2.0`; `mistral.rs` `MIT`. Zero dependency adoption.
9. **Existing Zwaan equivalent (`6c909ff7`):** `rust/crates/zwaan-cli/` + `zwaand/` + `zwaan-core` (Rust control plane + C++ `libggml` compute engine, zero Python).
10. **Potential integration cost:** High for ISQ SafeTensors ingestion (conflicts with GGUF-first scope unless requested); Low for black-box `mistral.rs` serving parity check.
11. **Expected bottleneck impact:** UX improvement only (SafeTensors onboarding); not a kernel/MoE decode bottleneck fix.
12. **Reproduction plan:** Optional `nootxlm` black-box serving comparison (`mistral.rs v0.9.5` vs Zwaan `6c909ff7`) on `Qwen2.5-0.5B` / `Qwen3.5-0.8B` (matched Q4_K_M GGUF, `F16` KV, continuous batching).

## `CF-21` — Mooncake (`v0.3.x`): Disaggregated KV `TransferEngine` (`TENT`) & Store
1. **Source URL:** https://github.com/kvcache-ai/Mooncake
2. **Commit SHA / version:** `v0.3.x` (`UNPINNED_FROM_SEARCH`).
3. **Relevant source files:** `mooncake-transfer-engine` / `TENT` docs cited via search; `NOT_INSPECTED`.
4. **Algorithm explanation:** Disaggregates prefill and decode clusters via **Transfer Engine** (`TENT`) supporting RDMA, TCP, and POSIX shared memory, backed by **Mooncake Store** (distributed DRAM + SSD KV pool) integrated with vLLM/SGLang/TRT-LLM connectors.
5. **Hardware requirements:** Multi-node datacenter RDMA/InfiniBand or high-bandwidth TCP cluster.
6. **Published measurement conditions:** Kimi / cluster-scale serving papers (`UNVERIFIED_EXTERNAL_CLAIM`).
7. **Limitations:** Over-engineered for single-host consumer/workstation inference; assumes distributed KV fabric.
8. **License considerations:** `Apache-2.0`.
9. **Existing Zwaan equivalent (`6c909ff7`):** Single-host `zwaan_paged_kv_migrate.cpp` (GPU↔Host) + `prefix_cache/trie.rs`.
10. **Potential integration cost:** Deferred — out of Z10-B single-host scope.
11. **Expected bottleneck impact:** None on single-host low-VRAM; relevant only to future multi-node enterprise serving.
12. **Reproduction plan:** `NOT_PLANNED` (no multi-node RDMA cluster).

## `CF-22` — AirLLM: Single-Layer `mmap` Disk Streaming Lower Bound
1. **Source URL:** https://github.com/lyogavin/airllm
2. **Commit SHA / version:** `UNPINNED_FROM_SEARCH`
3. **Relevant source files:** `NOT_INSPECTED`.
4. **Algorithm explanation:** Splits weights on disk, `mmap`s and loads **one transformer layer at a time** into VRAM, computes, then discards before loading the next layer (optional 4/8-bit `bitsandbytes`). Peak VRAM scales with 1 layer + activations instead of total model bytes.
5. **Hardware requirements:** `>=4 GB` VRAM + Python/PyTorch + fast SSD with room for sharded model.
6. **Published measurement conditions:** Claims running 70B+ models on 4 GB VRAM (`UNVERIFIED_EXTERNAL_CLAIM`; latency typically tens of seconds per token on dense disk streaming).
7. **Limitations:** Reads entire model from disk on **every single generated token**; mandatory Python/PyTorch/bnb stack; impractical decode latency for interactive chat.
8. **License considerations:** `Apache-2.0`.
9. **Existing Zwaan equivalent (`6c909ff7`):** `engine/src/zwaan_moe_streamer.cpp` & `zwaan_qwen2_layer_major.cpp` implement **double-buffered async layer-major DMA** (for **prefill**, NOT naive blocking per-token decode disk reads), reusing pinned staging buffers over `libggml`.
10. **Potential integration cost:** Excluded — Zwaan's async layer-major prefill + split-tier MoE decode strictly dominates AirLLM's blocking dense streaming.
11. **Expected bottleneck impact:** Negative vs Zwaan design (useful solely as theoretical VRAM-floor lower bound).
12. **Reproduction plan:** `NOT_PLANNED` (blocking dense NVMe streaming cannot compete with split-tier residency; cite strictly as design boundary).
