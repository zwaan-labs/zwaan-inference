# Zwaan Inference Architecture

Canonical architecture reference for Zwaan Inference (`v0.1.1-alpha.1` pre-release). Zwaan separates **control-plane policy** (Rust) from **native data-plane execution** (C++17) behind a frozen C99 ABI (`include/zwaan_engine.h`), layered over unmodified upstream GGML `1579b02` as a swappable compute substrate (`D-10`).

## Layered System Architecture

```mermaid
flowchart TD
    subgraph Consumers["Consumer Interfaces"]
        CLI["zwaan CLI (rust/crates/zwaan-cli)"]
        DAEMON["zwaand Daemon (Axum HTTP/SSE + flock)"]
        PY["zwaan Python SDK (NativeEngine / ZwaanClient)"]
        CABI["C99 Callers (include/zwaan_engine.h)"]
    end

    subgraph ControlPlane["Rust Control Plane (rust/crates/zwaan-core)"]
        HW["Hardware Discovery & Telemetry<br/>(hw_discovery/, telemetry/, PCI dedup, PSI, cgroup)"]
        CAP["GGUF Capabilities & Model Registry<br/>(gguf.rs, capabilities.rs, lora.rs)"]
        PLAN["Placement & Adaptive Control<br/>(planner/, vram_planner.rs, adaptive_control/, safety_floor.rs)"]
        SCHED["Z3 Continuous-Batching Scheduler<br/>(scheduler/, 8-state lifecycle, prefix trie)"]
        FFI["RAII FFI Bridge<br/>(engine/, ext_ffi.rs, Send + !Sync)"]
        HW --> PLAN
        CAP --> PLAN
        PLAN --> SCHED
        SCHED --> FFI
    end

    subgraph ABI["Public C99 ABI Boundary (include/)"]
        COREABI["libzwaan_native_engine<br/>47 frozen ZWAAN_API symbols (SOVERSION 1)"]
        EXTABI["libzwaan_native_ext<br/>57 optional ZWAAN_EXT_API symbols"]
    end

    subgraph NativeEngine["Native C++17 Execution Engine (engine/)"]
        NRT["libzwaan_native_runtime<br/>Arch catalog, Qwen2Runner, KV/PagedKV,<br/>ExpertCache, Spec framework, Tokenizer, Engram IO"]
        NCORE["libzwaan_native_core<br/>GGUF loader, ZwaanBufferPool, ResidencyController,<br/>Kernel dispatch, Autotune, CPU ISA"]
        GLM["Experimental ZAEF GLM Boundary<br/>(default-OFF GlmElasticCoordinator, bipolar slab)"]
        GLM -.->|"opt-in above owners"| NRT
        NRT --> NCORE
    end

    subgraph Substrate["Swappable Compute Substrate"]
        GGML["Unmodified GGML 1579b02 (0 patches)<br/>CPU / CUDA / Vulkan / Metal / ROCm-HIP"]
    end

    subgraph Reference["Isolated Optional Reference Oracle"]
        REF["libzwaan_engine.so / llama-server<br/>(opt-in differential oracle only)"]
    end

    CLI --> ControlPlane
    DAEMON --> ControlPlane
    PY --> DAEMON
    PY --> CABI
    CABI --> COREABI
    FFI -->|"--engine-backend native"| COREABI
    FFI -.->|"--engine-backend reference"| REF
    COREABI --> NRT
    EXTABI -.-> NRT
    NRT --> GGML
    NCORE --> GGML
    REF --> GGML
```

## Request, Memory & Graph Execution Lifecycle

```mermaid
flowchart LR
    A["Admission & Planning<br/>(Rust planner + C++ zwaan_admission.h)"] --> B["Z3 Scheduler Step<br/>(chunked prefill / mixed batch)"]
    B --> C["Qwen2Runner Graph Build / Reuse<br/>(ggml_backend_sched_t)"]
    C --> D["Memory Owners<br/>(ZwaanBufferPool + NativeKvCache / PagedKvCache<br/>+ ExpertCache + opt-in GLM bipolar slab)"]
    D --> E["GGML Compute Execution<br/>(CPU / CUDA backends)"]
    E --> F["GPU Greedy Argmax<br/>or Lazy Full Logits"]
    F --> G["PCG32 Sampling & Streaming<br/>(HTTP SSE / Python / C99)"]
    G --> H["Cancel / Watermark Rollback / Reclaim<br/>(or context invalidation)"]
```

## 1. Rust Control Plane

- **Workspace:** `rust/crates/{zwaan-core, zwaand, zwaan-cli}` — zero Python required at runtime.
- **`zwaan-core`:** Tokio-free shared library owning hardware discovery, GGUF inspection, placement planning, closed-loop safety control, continuous-batching scheduler, and RAII FFI wrappers.
- **`zwaand`:** Axum HTTP/SSE gateway with OS `flock` singleton guard, auth/rate-limiting queue, and a dedicated `zwaan-sched` OS thread bridging `TokioEventSink` without holding scheduler locks across HTTP I/O.
- **`zwaan-cli`:** Command-line entry point (`start`, `stop`, `plan`, `tune`, `doctor`, `bench`, `profile`, `replay`, `chat`, `inspect`, `status`).

## 2. Hardware Discovery & Resource Planning

- **Modules:** `rust/crates/zwaan-core/src/{hw_discovery, telemetry, planner, adaptive_control}/`, `vram_planner.rs`, `safety_floor.rs`.
- **Signals:** Deduplicates GPUs by canonical PCI bus ID across CUDA/Vulkan/ROCm; performs D3cold-safe NVML/sysfs probes; reads Linux `/proc/meminfo`, swap, cgroup v2 (`memory.max`, `memory.current`), Linux PSI (`/proc/pressure/memory`), CPU P/E/cache/NUMA/ISA topology, and multi-threaded DDR read bandwidth.
- **Placement regimes:** Classifies workloads across `FullGpu`, `PartialGpu`, `CpuOnly`, `HeteroMoe`, and `UnknownUpstreamFit` without hardcoded GPU names or fixed VRAM margins.
- **Closed-loop safety (`zwaan.d11_boundary.v1`):** Shares 1:1 PSI and reserve thresholds between Rust `ClosedLoopController` and C++ `ResidencyController` (`zwaan_admission.h`, `zwaan_sequence_boundary.h`). See [memory-planning.md](memory-planning.md).

## 3. Public C99 ABI

- **Header:** [`include/zwaan_engine.h`](../../include/zwaan_engine.h) (`libzwaan_native_engine.so`).
- **Contract:** Frozen at **`47` `ZWAAN_API` symbols** (`SOVERSION 1`, `1.0.0`), decoupled from product SemVer (`0.1.1-alpha.1`).
- **Hygiene:** Exposes opaque handles and versioned POD structs only. CI enforces zero `llama_`, `ggml_`, or `argus_` token leakage in `include/zwaan_engine.h`. See [`../api/c-abi.md`](../api/c-abi.md).

## 4. Native GGUF Loader

- **Modules:** `engine/src/zwaan_gguf_{loader,shards,kv,digest,i2s}.cpp`, `zwaan_bitnet_i2s.cpp`, `zwaan_quant_caps.cpp`.
- **Behavior:** Opens original model files strictly read-only (`D-10`). Validates GGUF v2/v3 headers, multi-shard `split.*` metadata, `quantize.imatrix.*`, dimension/alignment overflow bounds, duplicate tensors, and `ggml_type` ranges; computes low-RSS digests via `pread_exact`.
- **Quantization policy:** Enforces canonical weight vs. KV vs. compute dtype checks (`zwaan_quant_caps.{h,cpp}`) with zero silent dequant-to-F16/F32 amplification.
- **SafeTensors status:** Standalone `zwaan_safetensors_loader.cpp` is compiled and `VERIFIED_SYNTHETIC` only; full runner wiring is pending.

## 5. Native C++ Execution Engine

- **Libraries (`engine/CMakeLists.txt`):**
  - `libzwaan_native_core.so`: GGUF loader, `ZwaanBufferPool`, `ResidencyController`, CPU ISA probe, kernel dispatch, autotune.
  - `libzwaan_native_runtime.so`: Architecture catalog and ops, weight loader, KV/PagedKV, recurrent state, `ExpertCache`, MoE split/layer-major executors, `Qwen2Runner`, sampling, tokenizer, chat templates, Engram IO, and synthetic multi-GPU foundations.
  - `libzwaan_native_engine.so`: Thin `47`-symbol C99 ABI facade (`zwaan_native_abi_{lifecycle,exec}.cpp`).
- **Model support:** Composable architecture descriptors and ops (`zwaan_arch_*.cpp`, `zwaan_hybrid_*.cpp`, `zwaan_ssm_ops.cpp`, `zwaan_rwkv_ops.cpp`, `zwaan_qsa_ops.cpp`, `zwaan_hc_ops.cpp`, `zwaan_sparse_indexer.cpp`, `zwaan_encoder_ops.cpp`), tokenizer (`zwaan_tokenizer*.cpp`, `zwaan_chat_template.cpp`), and explicit-seed PCG32 sampling (`zwaan_sampling.cpp`).

## 6. Graph Construction & Execution Lifecycle

- **Modules:** `engine/src/zwaan_qwen2_{create,graph,eval,eval_mixed,eval_split,layer_major,lifecycle_seq,runner}.cpp`, `zwaan_qwen2_eval_helpers.cpp`, `zwaan_qwen2_eval_batch.inl`.
- **Execution:** Builds and reuses `ggml_backend_sched_t` graphs across CPU/GPU backends with transactional `recreate_sched` rollback on allocation failures.
- **Logits & argmax:** Reserves `n_outputs = 1` logits buffer by default (expanding dynamically only when multi-output masks are requested), with optional GPU-side greedy argmax to avoid copying full vocabulary logits every token.
- **Cancellation & rollback:** Normal append-only failures/cancels roll back in `O(1)` via watermarks; failed overwrite ranges mark the context invalid (`zwaan_context_is_invalid() == true`) instead of silently continuing with corrupted state.

## 7. Buffer Pool & Residency

- **Modules:** `engine/include_internal/zwaan_buffer_pool.h`, `zwaan_residency.h`, `zwaan_admission.h`, and matching `.cpp` sources.
- **Ownership:** Zero global singletons. Every `ModelWeightStore` (immutable shared weights) and `ZwaanBufferPool` (per-context mutable and scratch allocations) has explicit RAII ownership across 8 `BufferClass` tiers (`FileMappedImmutable`, `ModelWeightGpu`, `ModelWeightHost`, `ContextMutableGpu`, `ContextMutableHost`, `PinnedHostStaging`, `TempExecGpu`, `TempExecHost`).
- **Synchronization:** GPU and pinned-host reuse tracks per-slot `ggml_backend_event_t` events rather than global device syncs, supporting transactional partial-allocation rollback and separating file-backed mmap residency from anonymous RSS.

## 8. Contiguous & Paged KV Cache

- **Contiguous KV (`zwaan_kv_cache.h`, default):** Context-owned per-layer `[n_embd_kv, kv_size_padded]` tensors with non-transposed layout (`v_trans = false`) serving as the verified default oracle. Default KV dtype is `f16`; `q8_0` is policy-gated (`hd <= 256`, FlashAttention ON, Walsh-Hadamard rotated); `q4_0` KV is experimental opt-in only. See `zwaan_kv_policy.h`.
- **Paged KV (`zwaan_paged_kv.h`, `zwaan_paged_kv_{alloc,latent,seq,share,migrate,compact,caps,glm}.cpp`, opt-in):** Separates logical positions/blocks from physical tier slabs (`KvTier::Gpu`, `KvTier::Host`). Uses ABA-safe `BlockHandle {id, generation}` (`generation == 0` invalid), a 4-state lifecycle (`Free`, `PrivateWritable`, `SharedImmutable`, `Migrating`), COW on partial shared blocks, `exec_pins` blocking eviction during active graphs, and checksum-verified migration (the public C ABI `zwaan_kv_migrate_seq` is strictly synchronous). See [z2-paged-kv-design.md](z2-paged-kv-design.md).

## 9. ExpertCache & Heterogeneous MoE Execution

- **Modules:** `engine/include_internal/zwaan_expert_cache.h`, `zwaan_expert_cache_{groups,lfu,elastic,bipolar}.cpp`, `zwaan_moe_split_{exec,graphs,prefill,hybrid,hybrid_graphs,hybrid_batch}.cpp`, `zwaan_moe_streamer.h`, `zwaan_qwen2_layer_major.cpp`.
- **Layout:** One contiguous VRAM buffer holding shape/quant-grouped SoA arenas (uniform `K == 1` and heterogeneous `K > 1` groups sharing one byte budget).
- **Lifecycle:** `Free -> Promoting -> Ready -> InUse -> Evicting -> Free`. Promotions read raw quantized GGUF slices from `NativeGgufModel` (never `CPU_REPACK` scrambled buffers).
- **Policies:** `ExpertCacheMode::Off` is the default in control-plane admission. Layer-major P3 prefill and split-tier MoE decode are supported on eligible architectures; naive dynamic LRU and uncached Markov decode prefetch remain rejected on PCIe Gen3 x4. See [z10f-expert-cache-systemic-audit.md](z10f-expert-cache-systemic-audit.md).

## 10. Scheduler & Speculative Decoding

- **Continuous-batching scheduler (`rust/crates/zwaan-core/src/scheduler/`):** Single authoritative Z3 scheduler — never duplicated in C++ or Python. Implements an 8-state request lifecycle (`Queued`, `Admitted`, `Prefilling`, `Decoding`, `Completed`, `Cancelled`, `Failed`, `Reclaimed`), generation-safe `SeqSlot`, `prefix_cache/` trie, conservative `ResourceBudget` admission with bounded HOL-skip FIFO queueing, chunked prefill, mixed/staged batching, and bounded per-request output backpressure.
- **Adaptive speculative framework (`engine/src/zwaan_spec_*.cpp`, opt-in default-OFF):** Defaults to `ZWAAN_SPEC_MODE_OFF`. Composes Prompt-Lookup N-gram, Native MTP/NextN, EAGLE-3, Gemma-4 Assistant, and DFlash2 under one capability-aware controller (`zwaan_spec_framework.h`). See [z10f-adaptive-speculative-design.md](z10f-adaptive-speculative-design.md).

## 11. GGML Compute Substrate

- **Build:** `engine/cmake/ggml_substrate/` builds unmodified upstream GGML `1579b02545274244eb159d204218d8dfab37baf0` (**`0` GGML patches** after `pr33386` removal).
- **Linkage:** Native engine links zero `libllama` and zero `libgomp` in release builds (using Zwaan's persistent CPU thread pool in `engine/include_internal/zwaan_cpu_threadpool.h`).
- **Role (`D-10`):** GGML is a replaceable compute kernel backend, not the owner of Zwaan's memory, planning, scheduling, or ABI contracts.

## 12. Optional Extension ABI & Async Engram/PLE IO

- **Extension library:** `libzwaan_native_ext.so` exposes **`57` additive `ZWAAN_EXT_API` symbols** across five headers without altering the frozen `47`-symbol core ABI:
  - [`include/zwaan_encode.h`](../../include/zwaan_encode.h) (`8` symbols)
  - [`include/zwaan_encdec.h`](../../include/zwaan_encdec.h) (`10` symbols)
  - [`include/zwaan_mm.h`](../../include/zwaan_mm.h) (`11` symbols)
  - [`include/zwaan_spec.h`](../../include/zwaan_spec.h) (`20` symbols)
  - [`include/zwaan_diffusion.h`](../../include/zwaan_diffusion.h) (`8` symbols)
- **Engram/PLE IO ring (`zwaan_engram_budget.cpp`, `zwaan_engram_io_ring.{h,cpp}`):** Bounded async ticket ring (`Free -> Queued -> InFlight -> Ready -> Free`) with cancel drain guarantees. Optional `io_uring` runtime probe (`ZWAAN_ENABLE_IO_URING`) is OFF by default with `pread` fallback and zero `liburing` link dependency. See [z10f-engram-async-io-audit.md](z10f-engram-async-io-audit.md).

## 13. ZAEF Experimental Integration Boundaries

- **Modules:** `engine/include_internal/zwaan_glm_elastic.h`, `engine/src/zwaan_glm_{bipolar,elastic,fence}.cpp`, `zwaan_paged_kv_glm.cpp`, `zwaan_qwen2_glm.cpp`, `zwaan_expert_cache_{elastic,bipolar}.cpp`.
- **GLM Tier-B/C boundary (opt-in, default-OFF, experimental):** Sits strictly above `ZwaanBufferPool`, `PagedKvCache`, `ExpertCache`, and `RecurrentStateStore` — zero public C99 ABI changes and zero GGML patches. When enabled (`enable_glm_elastic=true` or `ZWAAN_GLM_ELASTIC=1`), manages one fixed bipolar backing slab shared between KV blocks and EC slots with monotonic chunk generations, per-stream fences, non-borrowable KV reserve floor, bucketed hysteresis, and transactional speculative freeze.
- **Lock hierarchy:** `PagedKvCache::mu_ < ExpertCache::promo_mu_ < GlmElasticCoordinator::mu_`. Reclaim callbacks must never re-enter `PagedKvCache`.
- **Fail-closed exclusions:** Rejects multi-group `ExpertCache`, UMA backends, heterogeneous CPU-KV/GPU-EC, `z10f_hybrid`, unsupported KV dtypes, excessive alignment overhead, and `SpecTx` combinations.
- **QST exclusion:** Split-Tier Co-Execution (QST) is research-only `NO-GO` and is not present in the production engine. See [`../research/zaef/README.md`](../research/zaef/README.md).

## Maturity Matrix

| Tier | Subsystems |
| --- | --- |
| **Current Default Implementation** | Rust control plane (`zwaan`, `zwaand`, `zwaan-core`), Z3 continuous-batching scheduler, frozen 47-symbol C99 ABI v1, read-only GGUF v2/v3 loader, `ZwaanBufferPool` & `ResidencyController`, contiguous `f16` KV cache, `Qwen2Runner` + GPU argmax + lazy logits, PCG32 sampling, unmodified GGML `1579b02` (`0` patches), zero `libllama`/`libgomp` |
| **Experimental / Opt-In (Default-OFF)** | Paged KV cache (`paged_kv`), `q8_0` rotated KV (policy-gated), `q4_0` KV (experimental drift), `ExpertCache` & split-tier MoE decode, `ZWAAN_CPU_REPACK`, Adaptive Speculative Framework (`ZWAAN_SPEC_MODE_OFF`), `libzwaan_native_ext` (57 symbols), `ZWAAN_ENABLE_IO_URING`, GLM Tier-B/C elastic memory (`enable_glm_elastic=true` / `ZWAAN_GLM_ELASTIC=1`), macOS CPU/Metal, Intel Vulkan UMA |
| **Future Goals / Synthetic-Only / Blocked** | SafeTensors runner wiring (`VERIFIED_SYNTHETIC` loader only), physical multi-GPU (`zwaan_mgpu_*` synthetic only) & distributed (`zwaan_core::distributed` synthetic only), physical AMD ROCm/HIP MI300X, physical Apple Silicon Metal, NVIDIA Blackwell (SM 10.0/12.0), L4/A100 native matrix, complete `qwen4exp` RAM-constrained parity |

## Sub-Documents in `docs/architecture/`

- **Core design:** [memory-planning.md](memory-planning.md) · [z2-paged-kv-design.md](z2-paged-kv-design.md) · [zwaan-legacy-retirement-policy.md](zwaan-legacy-retirement-policy.md) · [overview.md](overview.md) *(legacy redirect)*
- **Compatibility & registries:** [compatibility-expansion-policy.md](compatibility-expansion-policy.md) · [`compatibility-registry.json`](compatibility-registry.json) · [windows-compatibility-matrix.md](windows-compatibility-matrix.md) · [macos-compatibility-matrix.md](macos-compatibility-matrix.md) · [z4-architecture-matrix.md](z4-architecture-matrix.md) · [z8-capability-matrix.md](z8-capability-matrix.md) · [z8-format-quant-contract.md](z8-format-quant-contract.md)
- **Z10-Final audits & designs:** [z10f-adaptive-speculative-design.md](z10f-adaptive-speculative-design.md) · [z10f-architecture-expansion-plan.md](z10f-architecture-expansion-plan.md) · [z10f-engram-async-io-audit.md](z10f-engram-async-io-audit.md) · [z10f-expert-cache-systemic-audit.md](z10f-expert-cache-systemic-audit.md) · [z10f-muse-architecture-audit.md](z10f-muse-architecture-audit.md) · [z10f-subsystem-abi-escalations.md](z10f-subsystem-abi-escalations.md) · [z10f-unsloth-ud35-and-companion-audit.md](z10f-unsloth-ud35-and-companion-audit.md) · [z10f-unsupported-partial-grouping.md](z10f-unsupported-partial-grouping.md)
- **Z9 multi-GPU & distributed (synthetic):** [z9-abi-and-dependency-rfcs.md](z9-abi-and-dependency-rfcs.md) · [z9-architecture-audit.md](z9-architecture-audit.md) · [z9-execution-and-distributed.md](z9-execution-and-distributed.md) · [z9-external-hw-test-kit.md](z9-external-hw-test-kit.md) · [z9-topology-and-placement.md](z9-topology-and-placement.md)
- **Related guide:** [`../guides/architecture-and-adaptive-control.md`](../guides/architecture-and-adaptive-control.md)
