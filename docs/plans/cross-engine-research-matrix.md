# ARGUS Cross-Engine Technology Evaluation Matrix & Staged Integration Roadmap

> **Status:** Research & Architecture Compatibility Analysis ONLY (`NOT IMPLEMENTED`). For the Z5 FerrousLLM (`e0fa06ac`) source-level audit and updated competitive decision matrix (`#72`), see [`docs/research/z5-competitive-architecture-study.md`](../research/z5-competitive-architecture-study.md).
> **Scope:** Evaluates 12 core inference technologies across 8 reference engines (`llama.cpp/GGML`, `vLLM`, `SGLang`, `FlashAttention`, `FlashInfer`, `ExLlamaV2`, `PowerInfer`, `TensorRT-LLM`) for both **Low-VRAM Consumer (4–8 GB discrete + UMA)** and **High-VRAM Server (24–192 GB)** hardware.
> **Hard Constraints:** Zero mandatory Python/PyTorch/vLLM/SGLang runtime dependencies in ARGUS production engine; never import a full framework to reuse one kernel; every optimization must be capability-based and disableable; inspect existing GGML kernels before writing a second implementation.

---

## 1. Verified Baseline: What GGML & ARGUS Already Have (`VERIFIED` via local source inspection)

Before adopting external kernels or algorithms, these capabilities already exist in ARGUS's local GGML compute substrate (`scratch/llama.cpp-v240/ggml/src/ggml-cuda/` and `argus_cache/csrc/`):

| Capability | Existing Local Implementation | Verified Gap / Ceiling |
|---|---|---|
| **IO-Aware FlashAttention** | `fattn.cu`, `fattn-mma-f16.cuh`, `fattn-tile.cu`, `fattn-vec.cuh` — MMA/TILE/VEC across NVIDIA SM70–SM100 & AMD CDNA MFMA / RDNA WMMA; sparse-gather MMA (`flash_attn_mask_to_sparse_indices`); head dims `40..576` including Gemma-4 `512` & DeepSeek `576` MLA | `fattn-vec` reads quantized KV (`Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`) directly in-place (`need_f16_K/V = false`), **but** `fattn-mma-f16` & `fattn-tile` still dequantize K/V to F16 scratch during batched prefill (`fattn.cu:904-913`). No Hopper/Blackwell Warp-Specialized FP8 FA3 path yet. |
| **Fused Quantized Matmul / MoE** | `mmq.cu` (21 quant types incl. `Q4_0..Q8_0`, `Q2_K..Q6_K`, `IQ1_S..IQ4_NL`, `MXFP4`, `NVFP4`), `mmvq.cu` (decode GEMV), `mmid.cu` (grouped MoE `mul_mat_id`), `mmq-config-{ampere,blackwell,cdna,rdna2,rdna3,rdna3-5,pascal-dp4a}.cuh` | Solid consumer/server coverage; missing specialized INT4/FP16-mixed Marlin-style weight-only fused tensor-core GEMM for medium batches (`M = 16..64`) on SM80+ where `mmvq` saturates and `mmq` Q8_1 input quant adds overhead (`INFERRED`). |
| **Hybrid / Recurrent / Sparse Kernels** | `gated_delta_net.cu`, `gated-delta-net-mma.cu`, `gla.cu`, `ssm-scan.cu`, `ssm-conv.cu`, `lightning-indexer.cu`, `dsv4-hc.cu`, `moe-weighted-reduction.cu` | Already covers Mamba, DeltaNet, GLA, QSA lightning indexer, and HC residual fusion natively in GGML. |
| **CUDA Graphs** | `ggml-cuda.cu:3240-3565` — automatic `cudaGraphInstantiate` + `cudaGraphExecUpdate` + cluster launch attrs | Breaks or re-instantiates when graph topology/buffer pointers change (e.g., P3 per-layer expert pointer swap or host-KV split transitions); decode-only graph capture works cleanly when pointers stay fixed. |
| **Async CPU/GPU & MoE Staging** | `argus_cache/csrc/ggml_layer_prefill.cpp` (P3 layer-major single/double-buffered async CUDA DMA), `ggml_cuda_external.cu` (32 MiB pinned bounce ring + async H2D + parallel CPU unrepack), `ggml_split_attention.cu` + `ggml_decode_attention.cpp` (S1 GPU KV mirror + K1 AVX2 host attention + HEA parallel GPU\|\|CPU + LSE merge) | P3 gives verified `9.84x–10.83x` Gemma-4 and `2.79x` Qwen4 warm prefill speedups on 4 GB VRAM; decode on host MoE remains DDR-bandwidth bound (`~19–22 tok/s`) without persistent hot-expert caching (which only pays off when VRAM surplus exceeds KV + P3 needs). |
| **Speculative / MTP** | `argus_cache/csrc/argus_adaptive_mtp.h` (closed-loop Adaptive MTP controller) + `llama-server` draft/speculative | Currently tied to `llama.cpp` server slot loop; needs clean migration to ARGUS-owned decode scheduler in G3/G4. |

---

## 2. Technology Evaluation Matrix (12 Topics × 12 Criteria)

Priority legend for **Native Integration Path**:
`P1` Reuse existing kernel directly · `P2` Minimal native C/C++/CUDA adapter · `P3` Adapt algorithm into ARGUS native runtime · `P4` Custom kernel only with measured justification.

### Topic 1 — FlashAttention & IO-Aware Attention
- **Reference Engines:** FlashAttention (FA2/FA3), FlashInfer, GGML `fattn`, TensorRT-LLM.
- **ARGUS Fit:** Core primitive (`VERIFIED`). Already used via `GGML_OP_FLASH_ATTN_EXT`.
- **P3 Interaction:** Synergistic — keeps per-layer attention scratch `O(ubatch)` instead of `O(ubatch × n_ctx)`, which is why P3 1-layer compute workspace drops to `~114–136 MiB` on 4 GB GPUs.
- **Min VRAM / Host RAM:** Negligible (`< 16 MiB` scratch for F16/Q8); host RAM `0`.
- **HW Requirements:** FA2/GGML MMA: SM75+ / CDNA / RDNA3; FA3: SM90+ (Hopper/Blackwell); GGML Tile/Vec: SM60+ & CPU/Vulkan/Metal.
- **Quantized KV Support:** GGML `fattn-vec` supports `Q8_0/Q4_0/Q4_1/Q5_0/Q5_1` in-place; upstream FA2/FA3 is FP16/BF16/FP8 only (no GGUF block-quants).
- **Hybrid / Recurrent Compat:** Full (runs only on full/SWA/QSA attention layers; DeltaNet/SSM layers bypass it).
- **Perf Potential:** Consumer 4–8 GB: **High** (already captured via GGML `fattn` + ARGUS S1/K1). Server 24–192 GB: **High** on Hopper/Blackwell (`+20–40%` long-context FP16/FP8 prefill via FA3/FlashInfer, `INFERRED`).
- **Dep / Maint Cost:** Low for GGML reuse (`P1`); Medium for standalone FlashInfer/FA3 C++ headers (`P2`, header-only/CUDA template build, zero Python).
- **License / Attribution:** GGML (MIT), FlashAttention (BSD-3-Clause), FlashInfer (Apache-2.0).
- **Integration Path & Overlap:** **`P1` (keep GGML `fattn` as default)**; **`P2` optional SM90+ FP16/FP8 prefill adapter (FlashInfer/FA3 C++ templates)** ONLY in G4+ when server benchmarks justify it. Do NOT build a duplicate FA2 implementation.

### Topic 2 — PagedAttention & Block-Based KV Allocation
- **Reference Engines:** vLLM, FlashInfer, SGLang, TensorRT-LLM.
- **ARGUS Fit:** High for G3+ ARGUS-owned KV manager (`P3`). Replaces static contiguous `[n_ctx]` pre-allocation that wastes VRAM under multi-request or short prompts.
- **P3 Interaction:** Positive — freeing unused KV blocks during prefill leaves more live VRAM for P3 double-buffering (`buf=2`) on 4–16 GB GPUs! Requires page-table indirection in attention kernel or contiguous gather view.
- **Min VRAM / Host RAM:** Eliminates internal fragmentation (`~40–70%` KV VRAM savings at high concurrency); host page-table metadata `< 1 MiB`.
- **HW Requirements:** Any GPU/CPU (pure memory layout + block-table indexing).
- **Quantized KV Support:** Compatible, **but page size must NOT be hardcoded to 32 tokens yet (`G1.9`)**: the relationship between GGUF quantization block size (e.g., `QK8_0=32`, `QK4_0=32` along the **head_dim** vs **token** axis depending on K/V transpose layout!) and logical token page size (`16`, `32`, `64`) must be verified against physical tensor memory layout and microbenchmarks before choosing a default! Keep `page_tokens` configurable (`16 | 32 | 64`) in the future G3/G4 KV block allocator design.
- **Hybrid / Recurrent Compat:** **Partial / Careful separation required** (`VERIFIED`): Attention layers use block-paged KV, while DeltaNet/Mamba recurrent states are fixed `O(1)` per sequence and MUST live in a separate checkpointed state pool (cannot be token-paged!). SWA layers use ring-buffered blocks.
- **Perf Potential:** Consumer 4–8 GB (`n_seq=1`): **Medium** (VRAM savings enable longer ctx / `buf=2` without `-nkvo`). Server 24–192 GB (`n_seq>=4`): **Very High** (`2x–4x` concurrent throughput via memory efficiency).
- **Dep / Maint Cost:** Low (`~400–600` LOC pure C++/Rust block allocator in ARGUS native KV manager); zero vLLM/Python dep.
- **License / Attribution:** Clean-room algorithm implementation (`P3`, no vLLM code copied; Apache-2.0 concept).
- **Integration Path & Overlap:** **`P3` in G3/G4** (build ARGUS native KV manager with configurable `page_tokens ∈ {16, 32, 64}` + separate recurrent checkpoint pool; verify K/V physical layout and benchmark page sizes before locking a default!). Note: `llama.cpp` already does virtual cell shifting (`llama-kv-cache.cpp`), NOT true multi-sequence non-contiguous block paging for FlashInfer/PagedAttention.

### Topic 3 — Continuous Batching (Iteration-Level Scheduling)
- **Reference Engines:** vLLM, SGLang, TensorRT-LLM, `llama-server` (slot scheduler).
- **ARGUS Fit:** High for multi-client API server (`argusd` / G4 native runtime).
- **P3 Interaction:** **Nuanced (`VERIFIED`):** Mixing 1-token decode steps with large prefill batches inside one P3 pass hurts decode ITL (inter-token latency) if a 7K prompt blocks active decode slots for 11–21s. Requires chunked-prefill interleaving or dedicated prefill/decode phase policy.
- **Min VRAM / Host RAM:** Needs `n_seq_max` KV blocks + recurrent slots; on 4 GB consumer GPUs typically `n_seq=1..2`, on 24–192 GB servers `n_seq=16..256`.
- **HW Requirements:** None (scheduler algorithm).
- **Quantized KV Support:** Full.
- **Hybrid / Recurrent Compat:** Requires per-slot recurrent state table (`seq_id -> recurrent_slot`) and masked batching for DeltaNet/SSM steps (already supported in GGML `SSM_SCAN` / `GATED_DELTA_NET`).
- **Perf Potential:** Consumer 4–8 GB: **Low–Medium** (single-user dominant). Server 24–192 GB: **Very High** (`3x–10x` aggregate tok/s).
- **Dep / Maint Cost:** Low–Medium (`P3`, pure native scheduler in G4).
- **License / Attribution:** Clean-room algorithm (`P3`).
- **Integration Path & Overlap:** **`P3` in G4** (replaces `llama-server`'s `server-slot-sched.cpp` once ARGUS owns the native execution loop).

### Topic 4 — Chunked Prefill
- **Reference Engines:** vLLM (Sarathi-Serve), SGLang, `llama.cpp` (`n_ubatch` slicing).
- **ARGUS Fit:** High (`VERIFIED`). Already used in `ubatch` form (`n_ubatch=512`), plus G0.2 mid-prefill abort boundaries.
- **P3 Interaction:** **Direct trade-off (`VERIFIED`):** P3 amortizes loading 12–17 GB of host MoE weights once across ALL ubatches in a `decode()` call (`15 ubatches` -> 1 pass). Splitting a 7K prompt across 15 separate `decode()` calls would load host MoE weights 15× (destroying P3!). Therefore:
  - On **host-MoE P3 (consumer 4–16 GB)**: coalesce prompt chunks inside a single P3 pass (`ARGUS_P3_COALESCE=1`), yielding ONLY between layers/ubatches on explicit cancellation (G0.2).
  - On **Full-GPU / Server (24–192 GB, `n_cpu_moe=0`)**: interleave chunked prefill (`512–2048` tok) with active decode tokens to bound P99 ITL!
- **Min VRAM / Host RAM:** Lowers peak activation scratch `O(chunk_size)`.
- **HW Requirements:** None.
- **Quantized KV Support / Hybrid Compat:** Full (G0.1 proved bit-exact ubatch boundaries across DeltaNet/QSA/SWA!).
- **Perf Potential:** Consumer 4–8 GB: **Neutral/Negative if naively mixed with P3**; **Positive for Full-GPU dense**. Server 24–192 GB: **High** (eliminates TTFT-induced decode stalls).
- **Dep / Maint Cost:** Low (`P3` policy inside scheduler).
- **License / Attribution:** Clean-room (`P3`).
- **Integration Path & Overlap:** **`P3` in G4** — capability-gated: OFF during host-MoE P3 pass, ON for Full-GPU multi-tenant serving.

### Topic 5 — Automatic Prefix Caching (Content-Addressed KV Block Reuse)
- **Reference Engines:** vLLM (APC), SGLang, `llama-server` (slot prompt similarity).
- **ARGUS Fit:** Very High (`VERIFIED` — multi-turn system prompts & agent loops reuse 80–95% of prompt tokens!).
- **P3 Interaction:** Huge win! Skipping already-cached prefix blocks avoids redundant P3 host-MoE H2D passes entirely (cutting 11–21s TTFT to `< 0.5s` on warm multi-turn conversations!).
- **Min VRAM / Host RAM:** Zero extra VRAM when sharing immutable KV blocks; optional host-RAM LRU spillover tier (`--cache-ram`) reuses ARGUS's existing dynamic RAM budget.
- **HW Requirements:** None (token-block hashing + refcounted KV block table).
- **Quantized KV Support:** Full (hashing operates on `(parent_block_hash, token_ids[0..B], lora_id)`).
- **Hybrid / Recurrent Compat:** **Critical nuance (`VERIFIED`):** Pure attention prefixes can be truncated at any block boundary; hybrid DeltaNet/Mamba models can ONLY resume at block boundaries that ALSO saved a **recurrent state checkpoint** (which ARGUS already studied in `docs/measurements/hybrid-checkpoint-spacing-experiment.md`!).
- **Perf Potential:** Consumer 4–8 GB: **Very High** (multi-turn & agentic TTFT). Server 24–192 GB: **Very High**.
- **Dep / Maint Cost:** Low (`~250` LOC hash map + LRU over Paged KV blocks in G3/G4).
- **License / Attribution:** Clean-room (`P3`).
- **Integration Path & Overlap:** **`P3` in G3/G4** (unifies with Topic 2 Paged KV & Topic 6 RadixAttention; replaces ad-hoc `llama-server` single-slot prefix matching).

### Topic 6 — RadixAttention (Radix-Tree KV Prefix Sharing)
- **Reference Engines:** SGLang.
- **ARGUS Fit:** High as the exact data structure backing Topic 5 (APC) in G4 — a compact compressed radix tree (`RadixNode -> BlockIDs + optional RecurrentCheckpointHandle`) takes `< 300` LOC and strictly generalizes flat block hashing for multi-branch agent/tree-of-thought/few-shot workloads!
- **P3 Interaction:** Same huge TTFT win as APC; eviction order (LRU leaf-first) cooperates cleanly with G0.4 dynamic VRAM/RAM admission (can evict cold radix leaves to free VRAM for P3 `buf=2` before falling back to `buf=1`!).
- **Min VRAM / Host RAM:** Negligible tree metadata (`< 1 MiB`); KV blocks live in the unified Paged KV pool (GPU or tiered host RAM).
- **HW Requirements:** None.
- **Quantized KV Support:** Full.
- **Hybrid / Recurrent Compat:** Attach optional checkpoint snapshots at periodic radix edges (every `K` blocks or turn boundary) for DeltaNet/Mamba/SWA models; non-checkpointed internal splits fall back cleanly to nearest ancestor checkpoint.
- **Perf Potential:** Consumer 4–8 GB: **High** (coding assistants, multi-turn chat, shared system prompt). Server 24–192 GB: **Very High** (`2x–5x` TTFT reduction on structured/agentic workloads).
- **Dep / Maint Cost:** Low (`P3`, pure C++/Rust radix tree, zero SGLang/Python dep).
- **License / Attribution:** Clean-room algorithm (`P3`, SGLang is Apache-2.0).
- **Integration Path & Overlap:** **`P3` in G4** — build Topic 5 + Topic 6 together as ONE unified Radix-Paged KV allocator instead of two separate caches.

### Topic 7 — CUDA Graphs
- **Reference Engines:** GGML `ggml-cuda.cu`, vLLM, SGLang, TensorRT-LLM, ExLlamaV2.
- **ARGUS Fit:** High for **decode hot path** (`VERIFIED`), low/harmful for dynamic-pointer P3 prefill.
- **P3 Interaction:** **Incompatible with P3 layer-major prefill** (weights rebind per layer and batch sizes vary), **completely orthogonal to steady-state decode** (`batch=1..N` with fixed buffer addresses!).
- **Min VRAM / Host RAM:** Small (`~10–60 MiB` per captured batch-size bucket for driver graph metadata — must be budgeted under G0.4 on 4 GB GPUs!).
- **HW Requirements:** CUDA (`SM70+`) / HIP Graphs (ROCm); no-op fallback on CPU/Vulkan/Metal.
- **Quantized KV Support:** Full (so long as KV addresses stay fixed; paged block-table pointer indirection keeps graph topology static!).
- **Hybrid / Recurrent Compat:** Full when recurrent state buffers have fixed addresses and dynamic lengths are passed via device scalar/metadata buffers (avoiding host-side shape changes).
- **Perf Potential:** Consumer 4–8 GB: **Low–Medium** on host-MoE decode (CPU MoE dominates ~70% of step time), **High (`+15–35%`)** on Full-GPU dense small models (`Qwen2.5-0.5B`..`7B`). Server 24–192 GB: **High (`+20–50%` decode ITL reduction)** for small/medium batches.
- **Dep / Maint Cost:** Zero when reusing GGML's existing capture (`P1`), Low when bucketing batch sizes (`1, 2, 4, 8, 16`) in ARGUS G3/G4 native decode (`P2`).
- **License / Attribution:** GGML (MIT) + CUDA Runtime API.
- **Integration Path & Overlap:** **`P1` reuse GGML CUDA graph engine**; disable automatically during P3 prefill or under tight VRAM (`G0.4` admission check); add explicit bucketed decode graph capture in G3/G4.

### Topic 8 — Fused Quantized Kernels (MMQ / MMVQ / Marlin / ExLlamaV2 / FP8 / MXFP4)
- **Reference Engines:** GGML (`mmq.cu`, `mmvq.cu`, `mmid.cu`), ExLlamaV2 (EXL2), vLLM (Marlin / Machete / Cutlass FP8), TensorRT-LLM.
- **ARGUS Fit:** Core compute substrate (`VERIFIED`).
- **P3 Interaction:** Directly accelerates P3 compute phase (`compute_ms`), shrinking the compute window that `buf=2` DMA overlaps against — especially important for Qwen4 (`compute=15.0s` of `21.2s` warm prefill!).
- **Min VRAM / Host RAM:** Zero extra VRAM (in-place quantized weight reads save `4x` VRAM vs FP16!).
- **HW Requirements:** GGML `mmq`/`mmvq` covers SM61–SM100 + AMD CDNA/RDNA + CPU AVX2/AVX512/NEON; Marlin requires SM80+ (Ampere/Ada/Hopper); FP8/MXFP4 tensor cores require SM89+/SM100.
- **Quantized KV Support:** N/A (weight quantization; orthogonal to KV quant).
- **Hybrid / Recurrent Compat:** Full (standard linear projections & MoE `mul_mat_id`).
- **Perf Potential:** Consumer 4–8 GB: **High** (already strong in GGML `mmq`/`mmvq`; moderate `+10–20%` upside only on specific narrow-M GEMMs or Qwen4 `mmid` tuning, `HYPOTHESIS`). Server 24–192 GB: **High** for FP8 / Marlin / Blackwell FP4 (`+25–60%`, `INFERRED`).
- **Dep / Maint Cost:** **`P1` GGML reuse = minimal**; importing ExLlamaV2 EXL2 format violates "GGUF stays, no new format" and has high maintenance cost.
- **License / Attribution:** GGML (MIT), Marlin (Apache-2.0), ExLlamaV2 (MIT), TensorRT-LLM (Apache-2.0).
- **Integration Path & Overlap:** **`P1` stay on GGML `mmq`/`mmvq`/`mmid`** (which already supports 21 GGUF quants + MXFP4/NVFP4 across NVIDIA/AMD/CPU!). Do NOT adopt EXL2 format. Evaluate standalone **Marlin-style GGUF Q4_K/Q4_0 kernel (`P4`)** ONLY if microbenchmarks on target hardware prove `>= 15%` end-to-end gain over GGML `mmq`!

### Topic 9 — MoE Expert Scheduling (P3 Layer-Major, Hot-Expert Caching, PowerInfer Skew, Lookahead)
- **Reference Engines:** ARGUS P3 (`ggml_layer_prefill.cpp`), PowerInfer, vLLM (FusedMoE / EPLB), SGLang.
- **ARGUS Fit:** **ARGUS's primary competitive moat on constrained hardware (`VERIFIED`)!**
- **P3 Interaction:** IS P3 during prefill (`9.84x–10.83x` Gemma-4, `2.79x` Qwen4); during decode, PowerInfer-style hot-expert GPU caching & lookahead prefetch target the `~19–22 tok/s` host-MoE decode ceiling.
- **Min VRAM / Host RAM:**
  - **Prefill (P3):** 1–2 layers (`~408–910 MiB` VRAM transient).
  - **Decode (Hot-Expert Cache):** Verified in our earlier Colab/replay studies: on 4 GB GPUs, a static hot-expert pool displaces KV/P3 unless free VRAM surplus > `512 MiB` (`fits_constrained_budget` opportunity cost). On 12–24 GB GPUs (R2 regime), layer-granularity GPU MoE placement + lookahead prefetch wins cleanly without fragmenting KV!
- **HW Requirements:** PCIe async DMA (discrete GPU); CPU SIMD repack (`AVX2/AVX512/NEON`) for host experts.
- **Quantized KV Support / Hybrid Compat:** Full (`VERIFIED` on Gemma-4 SWA + Qwen4 DeltaNet/QSA/PLE).
- **Perf Potential:** Consumer 4–8 GB: **Very High** for P3 prefill (`VERIFIED`), **Low/Negative** for decode hot-expert cache when it steals KV VRAM, **Medium** for inter-layer router lookahead prefetch (`HYPOTHESIS` — T4 showed high prediction accuracy, end-to-end speedup still unverified!). Server 24–192 GB: **Medium–High** (grouped fused MoE + partial-VRAM R2 scheduling for 200B–600B MoE models).
- **Dep / Maint Cost:** Already owned in `argus_cache/csrc/` (`P1/P3`). Do NOT import PowerInfer's offline profiling format (breaks zero-prep GGUF UX!).
- **License / Attribution:** ARGUS native + GGML (MIT); PowerInfer (Apache-2.0 — concepts only).
- **Integration Path & Overlap:** **`P1/P3` evolve ARGUS's own P3 + G0.4 dynamic admission** into G3/G4 native MoE scheduler; gate decode hot-expert caching strictly behind measured VRAM surplus (`R2` 10–24 GB+) and gate lookahead prefetch behind end-to-end benchmark proof (`NOT YET VERIFIED`).

### Topic 10 — Asynchronous CPU/GPU Execution (Async DMA, Overlap, HEA Split Attention)
- **Reference Engines:** ARGUS (`ggml_cuda_external.cu`, `ggml_split_attention.cu`, `argus_hetero`), GGML `ggml-backend.cpp` (`argus_hetero_overlap`), PowerInfer.
- **ARGUS Fit:** Core architectural pillar (`VERIFIED` — `97.1%` DMA wait reduction `6774 ms -> 195 ms` on Gemma-4 `buf=2`).
- **P3 Interaction:** Directly powers P3 `buf=2` (CUDA copy stream + events + 32 MiB pinned ring + parallel CPU unrepack threads) and `ARGUS_HETERO_OVERLAP` (GPU shared expert || CPU routed expert).
- **Min VRAM / Host RAM:** `32 MiB` pinned host bounce ring (shared device-level pool per G0.3 — never duplicated across contexts!); `1x` extra slot VRAM for `buf=2` (dynamically admitted by G0.4).
- **HW Requirements:** Discrete GPU with `props.caps.async && props.caps.events` (`CUDA`/`ROCm`). Automatically disabled on UMA (`is_uma == true` where RAM->RAM copy is wasted work).
- **Quantized KV Support / Hybrid Compat:** Full (G0.2 verified exact async DMA drain on mid-prefill abort across SWA & DeltaNet/QSA).
- **Perf Potential:** Consumer 4–16 GB: **Very High** (`VERIFIED`). Server 24–192 GB: **High** ONLY when model exceeds VRAM (e.g., 400B–671B MoE on 1×80 GB H100); zero overhead (disabled) when Full-GPU!
- **Dep / Maint Cost:** Already owned in ARGUS C++/CUDA (`P1`); clean native CUDA stream abstraction transfers straight into G3/G4 without `llama.cpp`.
- **License / Attribution:** ARGUS native (MIT/Apache-2.0 compatible).
- **Integration Path & Overlap:** **`P1` keep & harden** (G0.3 shared device DMA pool + G0.4 dynamic admission already complete; move directly behind ARGUS native graph runner in G3/G4).

### Topic 11 — Speculative Decoding & Multi-Token Prediction (MTP)
- **Reference Engines:** ARGUS `argus_adaptive_mtp.h`, `llama.cpp` speculative, vLLM / SGLang (EAGLE / Medusa / N-gram / MTP), TensorRT-LLM.
- **ARGUS Fit:** High as an **optional zero-overhead-when-disabled module** (User Section 2 Decision #4).
- **P3 Interaction:** Orthogonal to prefill; during decode, MTP verifies `K` draft tokens in a single batched pass — **CRITICAL interaction with host-MoE**: verifying `K=4` tokens on host MoE costs almost the same DDR weight bandwidth as `1` token (arithmetic intensity rises `4x`!), making MTP/n-gram speculative decoding potentially `1.5x–2.5x` faster on host-MoE decode (`HYPOTHESIS` — must be benchmarked against acceptance rate & VRAM cost of MTP weights!).
- **Min VRAM / Host RAM:** Sidecar/embedded MTP weights (`~300–1000 MiB`, already placed on CPU experts via `MtpPlacement::SplitExpertsCpu` on 4 GB GPUs); n-gram prompt lookup draft costs `0 MiB` VRAM!
- **HW Requirements:** None (algorithmic; uses standard target model batch verify).
- **Quantized KV Support / Hybrid Compat:** **Careful rollback requirement (`VERIFIED`):** Rejected draft tokens MUST rewind KV AND DeltaNet/Mamba recurrent states! Full-KV models rewind trivially (`pos -= rejected`); hybrid recurrent models (like Qwen4 with native MTP head!) require saving/restoring recurrent state across draft verification (same partial-state checkpoint mechanism we just proved in G0.2!).
- **Perf Potential:** Consumer 4–8 GB: **High** for host-MoE decode & coding/editing (especially zero-VRAM n-gram lookup + native MTP!). Server 24–192 GB: **High** at low batch (`batch <= 8`), diminishes at high batch (`batch >= 32` compute-bound).
- **Dep / Maint Cost:** Low (`P3`, ARGUS already owns `argus_adaptive_mtp.h`).
- **License / Attribution:** Clean-room / ARGUS native.
- **Integration Path & Overlap:** **`P3` in G4** — keep `argus_adaptive_mtp.h` as optional module (0 hot-path cost when off); add zero-VRAM n-gram speculative drafting alongside native MTP once G3 native decode works.

### Topic 12 — Kernel Capability-Based Dispatch (Especially Dynamic Attention Backend Selection)
- **Reference Engines:** GGML `fattn.cu:760-887`, FlashInfer JIT/dispatch, TensorRT-LLM tactics, ARGUS `argus_backend.h` (G0.5).
- **ARGUS Fit:** Foundational rule of ARGUS v3 (zero GPU model-name heuristics!).
- **P3 Interaction:** Enables choosing optimal attention & matmul kernels independently per phase (1-layer P3 prefill vs 1-token decode vs multi-seq server batch) and per hardware capability.
- **Dynamic Attention Dispatch Dimensions (Required by Strategic Directive):**
  ```text
  AttentionDispatchKey = {
      head_dim_k, head_dim_v,          // e.g. 64, 128, 256, 512 (Gemma-4), 576/512 (MLA)
      gqa_ratio,                       // n_head / n_head_kv
      seq_len_kv,                      // active KV length (not static n_ctx!)
      batch_size_q,                    // 1 (decode) vs 2..16 (spec/batched) vs 64..2048 (prefill)
      kv_dtype,                        // F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, FP8
      kv_layout,                       // Contiguous, BlockPaged(B in {16,32,64}), HostTieredMirror(S1+K1)
      attn_arch,                       // FullCausal, SWA, QSA_SparseIndexed, MLA, Softcap/Sinks
      compute_capability,              // SM_ver / ROCm GFX / Vulkan subgroup / CPU AVX2|AVX512|NEON
      available_vram_bytes,            // live headroom for F16 dequant scratch vs in-place quant
  }
  ```
  - **Dispatch Decision Tree (Zero GPU Name Checks):**
    1. `kv_layout == HostTieredMirror && seq_len_kv > s1_mirrored_cells && batch_size_q <= k1_max`: -> **ARGUS HEA / K1 + S1 GPU Split Attention** (`ggml_split_attention.cu` + `ggml_decode_attention.cpp`).
    2. `attn_arch == QSA_SparseIndexed`: -> **GGML Sparse-Gather FlashAttention MMA** (`fattn.cu` `flash_attn_mask_to_sparse_indices`) + `lightning-indexer.cu`.
    3. `kv_dtype is quantized && batch_size_q <= 2`: -> **GGML `fattn-vec`** (zero F16 dequant scratch, reads quantized KV directly!).
    4. `kv_dtype is quantized && batch_size_q > 2 && available_vram < f16_scratch_need`: -> **Block-chunked attention or K/V tile path** (prevents `fattn-mma-f16`'s F16 KV materialization from OOMing on tight VRAM!).
    5. `compute_capability >= SM90 && kv_dtype in {F16, BF16, FP8} && head_dim in {64, 128, 256} && batch_size_q >= 32`: -> **Optional FA3 / FlashInfer C++ kernel adapter (`P2`, future G4+)** when compiled & benchmark-verified; else **GGML `fattn-mma-f16`**.
    6. Fallback across any SM / AMD / Vulkan / Metal / CPU: -> **GGML `fattn-mma-f16` -> `fattn-tile` -> CPU FlashAttention**.
- **Min VRAM / Host RAM:** `0` runtime overhead (O(1) struct check per graph build / phase switch; static capabilities cached once at device init per G0.5).
- **Dep / Maint Cost:** Low (`~150` LOC capability table in G3 native runtime).
- **License / Attribution:** ARGUS native + GGML (MIT).
- **Integration Path & Overlap:** **`P1 + P3` in G3** — wrap GGML's existing `fattn` capability queries inside ARGUS's `AttentionDispatchKey` selector so future optional FlashInfer/FA3 adapters plug in without touching graph builders!

---

## 3. Compact Cross-Engine Decision Summary

| Technology | Consumer (4–8 GB) Impact | Server (24–192 GB) Impact | Native Strategy | Target Phase |
|---|---|---|---|---|
| **1. FlashAttention / IO-Aware** | High (already via GGML) | Very High (+FA3/FP8 optional) | `P1` reuse GGML `fattn`; `P2` optional SM90+ adapter later | Existing + G4+ |
| **2. PagedAttention (configurable 16/32/64-tok blocks)** | Medium (saves KV VRAM for `buf=2`) | Very High (`2–4x` concurrency) | `P3` ARGUS native KV with configurable `16/32/64` page size (layout & bench gated) | G3 / G4 |
| **3. Continuous Batching** | Low–Medium | Very High (`3–10x` throughput) | `P3` ARGUS native iteration scheduler | G4 |
| **4. Chunked Prefill** | Negative inside P3; Good Full-GPU | High (low P99 ITL) | `P3` capability-gated (OFF under host-MoE P3, ON Full-GPU) | G4 |
| **5. Auto Prefix Caching** | Very High (warm multi-turn TTFT) | Very High | `P3` unified with Topic 6 (Radix + recurrent checkpoints) | G3 / G4 |
| **6. RadixAttention** | High (agent/coding loops) | Very High (`2–5x` TTFT) | `P3` `<300` LOC native radix tree over paged blocks | G4 |
| **7. CUDA Graphs** | High on dense; Low on host-MoE | High (`+20–50%` decode ITL) | `P1` reuse GGML graphs; bucketed decode capture, OFF in P3 | Existing + G3 |
| **8. Fused Quantized Kernels** | High (already via GGML `mmq`/`mmvq`) | High (+Marlin/FP8/MXFP4) | `P1` stay on GGML 21-quant `mmq`/`mmvq`/`mmid`; no EXL2 | Existing + G5 |
| **9. MoE Expert Scheduling** | **Very High** (P3 moat) | Medium–High (200B+ R2 MoE) | `P1/P3` ARGUS P3 + G0.4 admission; R2-only hot cache; gate lookahead | Existing + G4 |
| **10. Async CPU/GPU Execution** | **Very High** (`97%` DMA hide) | High (VRAM-overflow MoE) | `P1` keep ARGUS shared device DMA pool + HEA/overlap | Existing + G3 |
| **11. Speculative / MTP** | High (host-MoE + n-gram) | High (low batch) | `P3` optional zero-overhead module (`argus_adaptive_mtp` + n-gram) | G4 |
| **12. Capability Kernel Dispatch** | High (prevents OOM/wrong kernel) | Very High (SM75..SM100/CDNA) | `P1/P3` unified `AttentionDispatchKey` over GGML + optional adapters | G3 |

---

## 4. Staged Integration Roadmap (Aligned with G1–G5; Zero Code Added in G0)

1. **G1 (Thin Native C ABI + `libargus_engine`):** Zero new kernels. Keep GGML `fattn` / `mmq` / CUDA graphs and ARGUS P3/DMA untouched behind the thin C ABI while eliminating HTTP/subprocess overhead cleanly (keeping `llama-server` fallback until crash-isolation & parity gates pass).
2. **G2 (ARGUS-Owned Control Plane, GGUF Loader & Admission):** Move GGUF tensor inspection, G0.4 dynamic VRAM/RAM/cgroup/PSI admission, and G0.5 PCI/UUID hardware discovery into the single native control path so every execution policy is decided once before backend allocation.
3. **G3 (First Native Vertical Slice — `Qwen2.5-0.5B` Dense `F16 -> Q4_0 -> Q4_K_M`, Zero `libllama`):**
   - Build ARGUS-owned graph builder over isolated `libggml` compute substrate (`P1` reuse of GGML `fattn`, `mmq`, `mmvq`, CUDA graphs).
   - Implement **Topic 2 (Configurable `16/32/64`-token Block-Paged KV — physical quant layout & page-size benchmark gated before choosing default)** + **Topic 5 (basic prefix block reuse)** + **Topic 12 (`AttentionDispatchKey` capability dispatch)** natively from day 1 so we never rewrite a throwaway flat KV cache.
   - Differential-test every logit/token against `libllama` reference oracle.
4. **G4 (Native Hybrid/MoE Runtime, Server Scheduling & P3 Port):**
   - Port ARGUS P3 (`ggml_layer_prefill` + shared device DMA pool) and S1/K1/HEA directly onto ARGUS-owned graph execution (Gemma-4 + Qwen4 hybrid DeltaNet/QSA/PLE).
   - Add **Topic 6 (RadixAttention + recurrent state checkpoints)**, **Topic 3 (Continuous Batching)**, **Topic 4 (Full-GPU Chunked Prefill)**, and **Topic 11 (Optional Adaptive MTP + zero-VRAM n-gram speculative decoding)**.
5. **G5 (Remove `llama.cpp` from Production Build + Optional High-VRAM Accelerators):**
   - Drop `libllama` from production builds (retain only as optional dev/CI differential test oracle).
   - Benchmark-gate optional **`P2` FlashInfer/FA3 SM90+ C++ attention adapter** and **Marlin-style Q4 GEMM / R2 hot-expert caching / lookahead prefetch** — each strictly capability-based, disableable, and accepted ONLY on measured end-to-end speedup with zero correctness regression.
