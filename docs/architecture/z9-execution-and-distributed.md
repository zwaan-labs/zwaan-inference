# Z9.3 & Z9.4 Multi-GPU Execution & Distributed Foundations

- **Baseline commit:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`sprint/z9-architecture-rfcs`)
- **Planned C++ modules:** `engine/{include_internal,src}/zwaan_mgpu_{topology,transfer,exec}.{h,cpp}`
- **Planned Rust modules:** `rust/crates/zwaan-core/src/distributed/{protocol,transport,worker,coordinator}.rs`
- **Public C ABI impact:** Zero changes to frozen `47/47` `ZWAAN_ENGINE_ABI_VERSION = 1u` symbols (`include/zwaan_engine.h`). Optional v2 ABI surface is deferred to [`RFC-Z9-ABI-04`](z9-abi-and-dependency-rfcs.md).

---

## 1. Distributed Execution Limitations (Honest Disclosure)

> **MANDATORY DISCLOSURE (`6c909ff`):**
> - **No real multi-node network transport** (TCP/QUIC/gRPC/RDMA) is implemented or shipped.
> - **No NCCL, RCCL, MPI, or `ggml_backend_comm*` collective backend** is linked or wired into native builds (zero mandatory runtime dependencies preserved).
> - **No physical multi-GPU execution** has been verified. Local host is `i5-11300H`, `32 GB` DDR4, **single** `RTX 3050 Ti Laptop 4 GB` GPU (`CUDA 13.5.79`).
> - All multi-GPU execution paths, P2P transfers, collective sync latencies, and multi-node RPC tests are **`NOT_TESTED`** on physical hardware; offline simulation and mock-transport tests are strictly **`synthetic_test`** / **`analytical_estimate_not_measured`**.

---

## 2. C++ GGML Multi-Device Execution & Transfer (Z9.3)

Strictly internal to `engine/`, zero `libllama` dependencies, zero new GGML patches (interim CI `engine/patches/ggml-cpu-q40-repack-pr33386.patch` remains `INTERIM_RETAINED` under `D-04`/`Z10B-40`), zero `ARGUS_*` shims.

### 2.1 Module Responsibilities

| Module | Ownership & Responsibility | Single-GPU Behavior |
|---|---|---|
| `zwaan_mgpu_topology.{h,cpp}` | Live multi-device discovery over `ggml_backend_dev_*`, canonical PCI BDF dedup (reusing `zwaan_backend.h:61-86,433-457`), pairwise `P2pState` matrix (`Verified` / `Unsupported` / `Unknown`), per-device NUMA hint, capability flags, `device_index <-> pci_bus_id` map. | Returns 1-entry view wrapping `zwaan_backend_find_primary_gpu()`; zero probing loops or extra allocations. |
| `zwaan_mgpu_transfer.{h,cpp}` | Device-to-device copy engine: direct backend async copy when `P2pState::Verified`, else **double-buffered pinned host staging** (`2` ping-pong bounce buffers via `ggml_backend_dev_host_buffer_type`) with transparent **pageable fallback**. Manages transfer streams & completion `ggml_backend_event_t` rings. | Completely bypassed (`enabled == false`); existing `PinnedHostBuf` single-GPU path handles H2D/D2H directly. |
| `zwaan_mgpu_exec.{h,cpp}` | Multi-device runtime coordinator: per-device `ggml_backend_t` compute + optional transfer streams, per-device `ZwaanBufferPool` budget views, tensor placement binding (`device_index`), stage boundary activation passing, transactional multi-device alloc rollback, device-aware error records, abort/cancel fan-out, safe reverse teardown. | **Zero-overhead pass-through**: delegates straight to existing `Qwen2Runner` `[gpu_backend_, cpu_backend_]` scheduler (`zwaan_qwen2_runner.cpp:181-191`). |

### 2.2 Device-Local Allocation & Explicit Tensor Ownership
- **Per-device immutable weights:** Extend internal placement records from `bool on_gpu` (`zwaan_weight_loader.h:103`) to `int32_t device_index` (`-1` = CPU/mmap, `0..D-1` = owning discrete/UMA GPU). Each device gets its own packed `BufferHandle` chunk(s) inside `ModelWeightStore` respecting that device's `ggml_backend_buft_get_alignment()` and `ggml_backend_buft_get_max_size()` (`zwaan_weight_loader.cpp:461-462`), tracked in a **per-device byte ledger** rather than one aggregate `gpu_bytes_`.
- **Per-device mutable pool caps:** `ZwaanBufferPool` already stores `Slot::buft` and `Slot::dev` (`zwaan_buffer_pool.h:198-199`). Add optional per-device budget caps (`set_device_budget_cap(dev, bytes)`) so an OOM/trim on GPU `1` never silently evicts or miscounts GPU `0` buffers.
- **Explicit tensor ownership descriptor:** Every managed cross-device tensor records:
  - `owning_device_idx` (`-1` host, `0..D-1` GPU) + canonical `pci_bus_id`
  - `ggml_backend_buffer_t` handle & `BufferClass` (`ModelWeightGpu` immutable vs `ContextMutableGpu` / `TempExecGpu`)
  - `last_producer_stream` + `ready_event` (when `supports_events == true`)
  - `read_only_shared` flag (weights) vs single-owner mutable (KV/recurrent/activation bounce slot).
- **Per-device KV & hybrid state:** Attention layer `il` binds its K/V slab to `layer_owner[il]`. Shared `kv_source_layer` aliasing is **forbidden** across different devices unless replicated or routed through explicit transfer (fail closed at creation). Hybrid recurrent layers keep `RecurrentStateStore` slab co-located with their owning device (preserving atomic joint KV+recurrent rollback).

### 2.3 Safe Buffer Lifetime & Reverse Teardown Order
Mirroring `Qwen2Runner::~Qwen2Runner()` (`zwaan_qwen2_runner.cpp:20-71`) and `NativeWeightModel::~NativeWeightModel()` (`zwaan_weight_loader.cpp:127-135`), multi-device teardown executes in strict reverse dependency order:
1. Signal `cancel_flag_` across all devices and clear abort callbacks (waiting for `cb_inflight_ == 0`).
2. Flush background expert promoters / pending async transfer queues across all devices.
3. Synchronize **every** active transfer & compute stream and pending `ggml_backend_event_t` before freeing any slot (`zwaan_buffer_pool.cpp:192-200`, `zwaan_paged_kv_alloc.cpp:270-280`).
4. Free all `ggml_backend_event_t` objects and cached `ggml_cgraph` metadata contexts.
5. Free staging bounce rings (both ping-pong pinned buffers and pageable fallbacks).
6. Destroy KV caches, recurrent stores, split executors, and per-device `ZwaanBufferPool` entries.
7. Free `ggml_backend_t` transfer streams first, then compute streams, then detach/destroy CPU threadpool.
8. Free `ModelWeightStore` GPU buffers & CPU `buffer_from_ptr` wrappers **before** unmapping `NativeGgufModel` mmap shards.

### 2.4 Double-Buffered Pinned Host Staging & Pageable Fallback
When `src_dev != dst_dev` and `P2pState != Verified` (e.g., consumer PCIe laptops/desktops without ACS/P2P, cross-NUMA root complexes, iGPU+dGPU):
1. Allocate **two** fixed-size staging slots (`slot[0]`, `slot[1]`) of `chunk_bytes` (dynamically clamped by free RAM & safety floor; never fixed multi-GiB constants) using `ggml_backend_dev_host_buffer_type` (skip pinning for UMA targets, `zwaan_backend.h:554-559`).
2. If pinned allocation fails or host memory pressure is `ELEVATED`/`CRITICAL` (`zwaan_admission.h`), transparently fall back to pageable `std::vector<uint8_t>` buffers and record `staging_mode = "pageable_fallback"` + `fallback_reason` in telemetry (preserving correctness over speed; zero crash).
3. Pipeline chunks `c = 0..C-1` across ping-pong slot `s = c & 1`:
   - Wait `slot[s].h2d_done` (ensuring `dst_dev` finished reading prior chunk from host slot `s`)
   - Enqueue async D2H `src_dev -> slot[s]` on `src_xfer_stream`; record `slot[s].d2h_done`
   - Wait `slot[s].d2h_done` on `dst_xfer_stream` (or host sync if cross-backend events unsupported)
   - Enqueue async H2D `slot[s] -> dst_dev` on `dst_xfer_stream`; record `slot[s].h2d_done`
4. **UMA shortcut:** When either endpoint shares host RAM, skip the host bounce copy when direct mapped access is supported; otherwise perform one single-direction copy.

### 2.5 Async Copies, Event Sync & Compute/Transfer Overlap
- **Per-device streams:** One `compute_backend` stream + one optional `transfer_backend` stream per discrete GPU (reusing the `NativeMoEStreamer` pattern, `zwaan_moe_streamer.cpp:151-159`, and `ExpertCache` pattern, `zwaan_expert_cache.cpp:587-593`).
- **Event-driven handoff (no global device sync):** Producers record `ggml_backend_event_record(ev, src_stream)`; consumers call `ggml_backend_event_wait(dst_stream, ev)` only when both devices belong to the same backend/event domain. Across incompatible backend types (e.g., CUDA <-> Vulkan), fall back explicitly to host-side `ggml_backend_event_synchronize(ev)` before submitting the consumer command and increment `cross_backend_host_sync_count`.
- **Null-event safety:** If `ggml_backend_event_new()` returns `nullptr`, synchronously drain only the specific producer stream (never silently skip synchronization; matches `zwaan_buffer_pool.cpp:419-423`).
- **Bounded compute/transfer overlap:** Overlap stage `k`'s compute on `dst_dev` with chunk `c+1` D2H/H2D staging on transfer streams (pipeline microbatches / layer-major MoE prefetch). Never queue unbounded in-flight transfers — bounded ring depth `<= 2` (or `ring_slots` config).

### 2.6 Device-Aware Errors, Partial-Allocation Rollback, OOM, Cancel & Unload
- **Device-aware error record:** Internal `MgpuError { ExecStatus status; int32_t device_idx; std::string pci_bus_id; std::string backend_name; std::string stage; std::string message; }`, formatted cleanly into thread-local `zwaan_last_error_message()` at the C ABI boundary.
- **Partial-allocation rollback:** Multi-device weight load, KV slab creation, and staging-ring allocation track acquired handles in a reverse-ordered rollback list. Any failure on GPU `k` frees GPU `k`'s partial buffers **and** rolls back GPUs `0..k-1`, leaving zero VRAM leaks (matching `acquire_batch()` at `zwaan_buffer_pool.cpp:369-378`).
- **Runtime OOM handling:** On OOM during optional buffer expansion (e.g., expert cache or prefix cache), trim idle device-local pooled slots first; if still insufficient, fail closed with `ZWAAN_STATUS_OUT_OF_MEMORY` (never silently spill or drop a user-selected GPU).
- **Mid-execution cancellation:** `cancel()` sets a shared atomic `cancel_flag_` visible to every device's `ggml_abort_callback` trampoline and async transfer loop (`zwaan_qwen2_runner.cpp:73-103`). On abort:
  - Drain in-flight transfers/events on all participating devices before freeing/reusing scratch buffers.
  - Append-only batches roll back KV + recurrent state atomically across all devices.
  - In-flight KV overwrite or failed cross-device rollback marks the entire distributed context `invalidated_ = true` (`ZWAAN_STATUS_CONTEXT_INVALID`) — zero partial state corruption.
- **Unload safety:** Caller/coordinator drains active requests before invoking teardown (§2.3); zero dangling `ggml_tensor*` or borrowed logits pointers survive unload.

### 2.7 Single-GPU Pass-Through Invariant
When `topology.active_gpu_count <= 1`:
- `zwaan_mgpu_exec` does **not** allocate extra transfer streams, staging rings, or event arrays.
- All weight binding, graph scheduling, KV caching, and sampling stay on the existing single-GPU `Qwen2Runner` code path with **zero added dispatch overhead or memory footprint**.

---

## 3. Rust Distributed Serving Foundations (Z9.4)

Target crate path: `rust/crates/zwaan-core/src/distributed/{protocol,transport,worker,coordinator}.rs`. Zero new mandatory crates in `rust/Cargo.toml`.

### 3.1 Local Multi-GPU vs Multi-Node Separation
- **Local multi-GPU (`WorkerLocation::LocalInProc`):** Single OS process, shared `ModelWeightStore` mmap, direct C++/GGML `zwaan_mgpu_exec` coordination, zero network serialization, shared `SafetyFloorTracker`.
- **Multi-node (`WorkerLocation::RemoteNode`):** Separate OS processes/hosts communicating strictly over the `Transport` trait with explicit framing, versioned messages, heartbeats, and network-partition fault handling. **Never** assume shared memory, shared filesystem paths, or reliable delivery across remote workers.

### 3.2 Component Architecture

```mermaid
flowchart LR
    Client["HTTP / OpenAI Client (zwaand)"] --> Coord["Coordinator (coordinator.rs)"]
    Coord -->|"compatibility + routing + credits"| LocalW["Local Worker (LocalInProc)"]
    Coord -->|"Transport trait (protocol.rs)"| MockT["MockTransport (synthetic_test)"]
    MockT -.-> RemoteW["Remote Worker Stub (worker.rs)"]
    Coord -.->|"future opt-in RFC-Z9-DEP-01"| NetT["Real Network Transport (NOT_SHIPPED)"]
```

### 3.3 Protocol, Transport, Worker & Coordinator Contracts

| Concern | Module | Design Contract |
|---|---|---|
| **Message framing & versioning** | `protocol.rs` | Explicit `protocol_version: u32`, `request_id: String` (propagating `X-Request-Id`), `message_id: u64`, typed envelopes (`Hello`, `Capabilities`, `Heartbeat`, `LoadModel`, `SubmitBatch`, `TokenDelta`, `Cancel`, `Drain`, `Unload`, `Error`). Strict size cap per frame (prevents OOM on malformed payloads). |
| **Transport abstraction** | `transport.rs` | Async/pollable trait (`send`, `recv`, `close`, `is_healthy`, `peer_id`) decoupled from wire encoding. Supports deterministic bounded deadlines and clean disconnect signaling. **Zero production TCP/RDMA/gRPC dependency shipped.** |
| **Worker lifecycle** | `worker.rs` | Strict FSM: `Starting -> Probing -> Ready -> Draining -> Unloading -> Stopped` (or `Faulted -> Quarantined`). `/ready` reflects `Ready` only; `Draining` stops new admissions while completing or timing out in-flight requests before unload (mirroring `zwaand` Z7.1 contracts). |
| **Capability negotiation** | `protocol.rs`, `worker.rs` | Handshake exchanges `abi_version`, `protocol_version`, `ClusterTopology` (per-device VRAM/UMA/P2P/ISA/NUMA), supported backends, `NativeRuntimeCaps` (`moe`, `p3`, `paged_kv`, `flash_attn`, `quant_dtypes`). Coordinator rejects incompatible workers fail-closed before routing any request. |
| **Model identity compatibility** | `coordinator.rs` | Requires exact match across: `verified_model_sha256` (rejects `sampled-fp-v1` / unverified IDs for cross-worker state/KV sharing), `tokenizer_sha256`, `model_revision`, `arch_kind`, `rope_config`, `kv_type_k/v`, `block_size`, `compat_digest`, and `adapter_id` (mirrors `PrefixIdentity`, `zwaan_paged_kv.h:72-89`, and `StateCompatDescriptor`, `zwaan_state_compat.h:124-217`). Never routes by filename alone. |
| **Routing & affinity** | `coordinator.rs` | Topology-aware routing picks feasible worker(s) using `distributed::placement`; optional sticky routing by `(model_id, isolation_domain, prefix_digest)` to preserve warm prefix caches without exposing cross-tenant metadata. |
| **Timeout & cancellation** | `coordinator.rs`, `worker.rs` | Propagates `request_id` + deadline + `Cancel` frame on client disconnect (`CancelOnDrop`) or server timeout (`504`). Worker aborts local context via `zwaan_context_cancel()` and emits terminal `Cancelled` ack to confirm slot reclamation. |
| **Backpressure** | `coordinator.rs`, `transport.rs` | Bounded per-worker in-flight credits + bounded queue depth. Saturated workers trigger typed `Overloaded` -> HTTP `429` with `Retry-After` (matching Z7.1 `zwaand` semantics). Slow SSE consumers obey `SlowConsumerPolicy` without stalling peers. |
| **Failure recovery** | `coordinator.rs` | Missed heartbeats or transport errors transition worker to `Suspect -> Faulted -> Quarantined`. In-flight requests assigned to the faulted worker fail explicitly (typed `503` or partial-stream error event) — never silently replay non-idempotent state or leak slots. Quarantined workers require explicit re-probe before re-admission. |
| **KV ownership** | `worker.rs`, `coordinator.rs` | Single authoritative owning worker/device per active sequence and block (`BlockHandle` generation semantics). Cross-worker KV reuse/migration is disabled unless verified full `model_sha256` + `StateCompatDescriptor` + explicit matching `isolation_domain` all pass (**private-by-default `None`**). |
| **Observability** | `coordinator.rs`, `worker.rs` | Lock-free atomic counters (no locks in decode hot path): per-worker queue depth, credits, active seqs, RTT/timeout/cancel/error/quarantine counts, per-device VRAM headroom, cross-device transfer bytes & sync fallbacks. Scrubs filesystem paths, tokens, usernames, hostnames, and raw PCI IDs from exported diagnostics. |
| **Deterministic mock transport** | `transport.rs` | In-memory channel-based `MockTransport` supporting deterministic scriptable latency, packet/frame drop, disconnect injection, version mismatch, OOM, timeout, and backpressure credit exhaustion for CI offline testing. Every run tagged **`workload_kind: "synthetic_test"`**. |

### 3.4 Deferred Follow-Ups
- Real network transport (`TCP/TLS`, `QUIC`, `gRPC`, or `GGML-RPC` plugin) and collective backends (`NCCL`, `RCCL`, `MPI`) require approval under [`RFC-Z9-DEP-01`](z9-abi-and-dependency-rfcs.md).
- Cross-request HTTP prefix reuse across workers awaits [`RFC-Z9-ABI-02`](z9-abi-and-dependency-rfcs.md) (`ABI-GATE-02`, `#30`/`#45`).
- Persistent/cross-node serialized KV snapshots await [`RFC-Z9-ABI-03`](z9-abi-and-dependency-rfcs.md) (`ABI-GATE-03`, `#31`).
