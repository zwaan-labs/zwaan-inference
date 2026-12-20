# Architecture Overview

Zwaan Inference separates **control plane policy** from **native data plane execution** behind a backend-independent C99 ABI ([`include/zwaan_engine.h`](../../include/zwaan_engine.h)).

## Layer Responsibilities

1. **Consumer Interfaces**
   - `zwaan` CLI and `zwaand` OpenAI-compatible HTTP/SSE gateway (`rust/crates/zwaan-cli`, `rust/crates/zwaand`)
   - `zwaan` zero-dependency Python SDK (`zwaan/client.py`)
   - Public C99 ABI (`include/zwaan_engine.h`) with versioned POD structs and opaque handles
2. **Control Plane (`rust/crates/zwaan-core`)**
   - Physical hardware discovery with PCI bus deduplication across CUDA/Vulkan/ROCm backends
   - GGUF metadata inspection and 5-regime memory/offload planning
   - Safe RAII Rust FFI wrapper (`Send + !Sync` contexts, atomic cancellation, borrowed logits lifetimes)
   - **Single authoritative Z3 continuous-batching scheduler (`zwaan_core::scheduler`):** 8-state request lifecycle (`Queued`, `Admitted`, `Prefilling`, `Decoding`, `Completed`, `Cancelled`, `Failed`, `Reclaimed`), generation-safe `SeqSlot` ownership, conservative upfront `ResourceBudget` admission with bounded HOL-skip FIFO queue, chunked prefill, mixed or staged continuous batching, bounded per-request output buffers with backpressure, and `HardwareExecutionSnapshot` telemetry (`EventSink` keeps `zwaan-core` tokio-free; `zwaand` plugs in `TokioEventSink` + per-request `RequestCancelHandle` on a dedicated `zwaan-sched` OS thread without holding scheduler locks across HTTP I/O). Scheduling policy is NOT duplicated in C++ or Python.
3. **Native Core & Runtime (`engine/`)**
   - `libzwaan_native_core.so`: GGUF loader & validation, `ZwaanBufferPool` ownership tracking, `ResidencyController` mmap/page-cache management
   - `libzwaan_native_runtime.so`: Architecture descriptors, weight materialization (zero-copy CPU mmap + GPU offload), contiguous default KV cache + opt-in heterogeneous paged KV cache (`paged_kv=false` default), graph execution (`Qwen2Runner` with single-lock slot snapshot & coalesced `std::memset` mask fill), byte-level BPE tokenizer, canonical-stream (`1u`) explicit-seed PCG32 per-sequence RNG
   - `libzwaan_native_engine.so`: All `47` canonical C99 ABI v1 symbols (`zwaan_*`: `41` base + `5` Z2 paged KV + `1` Z3 read-only `zwaan_context_get_exec_stats`), zero `libllama`, zero `libgomp`, and zero `argus_*` symbol dependencies (legacy `argus_*` compatibility libraries available opt-in via `-DZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON`)
4. **Compute Substrate**
   - `libggml` (CUDA, CPU, Vulkan, HIP backends) treated as a replaceable compute kernel substrate rather than an architectural owner
5. **Temporary Reference Backend**
   - `libzwaan_engine.so` and patched `llama-server` act as transition coverage and differential correctness oracle until G4/G5 complete native parity

For deep legacy subsystem documentation (P3 layer-major MoE prefill, S1/K1 KV tiers, HEA split attention), see [`docs/architecture.md`](../architecture.md).
