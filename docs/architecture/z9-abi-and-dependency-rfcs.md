# Z9 ABI, Dependency & Scope Reconciliation RFCs

- **Baseline commit:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`sprint/z9-architecture-rfcs`)
- **C ABI invariant:** `include/zwaan_engine.h` remains frozen at **`ZWAAN_ENGINE_ABI_VERSION = 1u`**, **`47/47` `^ZWAAN_API ` symbols**. Zero changes to `include/zwaan_engine.h`, `Cargo.toml`, `Cargo.lock`, or `pyproject.toml` are performed or pre-approved by this document.
- **Status:** Design RFCs and issue reconciliation **awaiting explicit maintainer approval** for any dependency or ABI gate.

---

## RFC-Z9-DEP-01 — Optional Feature-Gated Collective & Transport Backends

- **Status:** `PROPOSED` (zero mandatory dependencies installed)
- **Scope:** NCCL, RCCL, MPI, GGML-RPC, and runtime `ggml_backend_comm_*` discovery.

### Problem
Multi-GPU tensor parallelism and multi-node serving eventually benefit from optimized collectives (NCCL on NVIDIA, RCCL on AMD, MPI across clusters) or remote GGML-RPC backends. Adding any of these as a hard link/compile dependency violates Zwaan's lean zero-bloat packaging contract (`AGENTS.md §1`, base CPU wheel `dependencies = []`, zero bundled proprietary libraries).

### Design
1. **Zero mandatory runtime dependencies:** Base builds (`-DZWAAN_BUILD_REFERENCE=OFF`), `zwaan-inference` CPU wheel, and default `rust/Cargo.toml` remain completely free of NCCL, RCCL, MPI, gRPC, and RDMA libraries.
2. **CMake opt-in gates (default `OFF`):**
   - `-DZWAAN_ENABLE_NCCL=OFF` (NVIDIA collectives plugin)
   - `-DZWAAN_ENABLE_RCCL=OFF` (AMD ROCm collectives plugin)
   - `-DZWAAN_ENABLE_MPI=OFF` (multi-node MPI transport plugin)
   - `-DZWAAN_ENABLE_GGML_RPC=OFF` (GGML RPC backend; note `"rpc"` is already in `zwaan_is_allowed_ggml_backend_family()`, `zwaan_backend_loader.h:267`, though no Zwaan coordinator uses it today).
3. **Dynamic proc-address discovery (zero link-time coupling):**
   - Follow the exact existing pattern used for `ggml_backend_set_n_threads` and `ggml_backend_set_abort_callback` in `engine/src/zwaan_qwen2_create.cpp:54-60,72-79`:
     probe optional future upstream `ggml_backend_comm_*` symbols via `ggml_backend_reg_get_proc_address(reg, "...")`.
   - Verified on `6c909ff`: **zero** `ggml_backend_comm` symbols exist in the repository today; if absent at runtime, fail closed for collective-only modes (e.g., TP requiring all-reduce) or fall back explicitly to host-staged PP with logged reason.
4. **Separate plugin distribution (if approved later):** Follow the disjoint `zwaan_cuda/` plugin wheel pattern (`AGENTS.md §1`) — never redistribute vendor proprietary binaries in base wheels.
5. **Fail-closed semantics:** When a user explicitly requests `--collective nccl` / `rccl` / `mpi` and the plugin/symbols are unavailable, return `ZWAAN_STATUS_UNSUPPORTED` (never silently degrade to slow host-staged copies).

### Approval Gate
Explicit user approval required before adding any CMake find_package, Cargo crate, or Python optional extra.

---

## RFC-Z9-ABI-01 — Async Request-Level DMA Migration (`ABI-GATE-01`, Issue `#30`)

- **Status:** `PROPOSED / DEFERRED` (requires explicit user ABI approval)
- **Current code evidence (`6c909ff`):**
  - `include/zwaan_engine.h:554-557`: `zwaan_kv_migrate_seq(ctx, seq_id, target_tier)` exposes no async parameter and explicitly documents synchronous completion.
  - `engine/src/zwaan_native_abi_exec.cpp:488`: hardcodes `async_transfer = false`:
    `ctx->runner->kv_migrate_seq(seq_id, target_tier == 1u ? KvTier::Gpu : KvTier::Host, false);`
  - Underlying C++ engine already supports `async_transfer = true` with `ggml_backend_event_t` recording (`engine/src/zwaan_paged_kv_share.cpp:154-165,190-195`) and `migrate_block_locked` / `complete_migration_locked` (`engine/src/zwaan_paged_kv_migrate.cpp:22-151`).
  - Hybrid restriction: `engine/src/zwaan_qwen2_lifecycle_seq.cpp:495-499` rejects single-`seq_id` migration when another active sequence uses a different tier because `RecurrentStateStore` is slab-scoped.

### Proposed Additive Contract (Do Not Add Until Approved)
Keep v1 `zwaan_kv_migrate_seq` strictly synchronous (`47/47` unchanged). Introduce an opt-in opaque handle or versioned status-poll contract (either additive v1 symbols if approved or part of v2):
- `zwaan_kv_migrate_begin(ctx, seq_id, target_tier, flags, out_mig_handle)` — validates active seq, pins source blocks (`exec_pins`) to block eviction/COW/write during DMA, enqueues async copy + records event, returns immediately with `ZWAAN_STATUS_OK` (or `UNSUPPORTED` if backend lacks events / hybrid cross-seq tier mismatch).
- `zwaan_kv_migrate_poll(ctx, mig_handle, out_state)` — non-blocking poll (`PENDING`, `COMPLETED`, `FAILED`, `CANCELLED`).
- `zwaan_kv_migrate_wait(ctx, mig_handle, timeout_ms)` — bounded wait + post-migration checksum verify **before** committing tier switch and freeing source slots (`zwaan_paged_kv_migrate.cpp:124-137`).
- `zwaan_kv_migrate_cancel(ctx, mig_handle)` — cancels/drains pending transfer, preserves source block intact, releases destination slot & pins.

### Safety Invariants
1. **No write/evict while migrating:** `BlockState::Migrating` (`zwaan_paged_kv.h:35`) + `exec_pins` block `eval_batch`, `COW`, `rollback`, and `seal`.
2. **Destroy barrier:** `zwaan_context_free()` synchronizes and frees all pending migration events before releasing slab buffers (`zwaan_paged_kv_alloc.cpp:270-280`).
3. **Borrowed logits invalidation:** `logits_generation` increments when migration begins/completes.

---

## RFC-Z9-ABI-02 — `isolation_domain`, `seal_seq_prefix` & `attach_cached_prefix` (`ABI-GATE-02`, Issues `#30` / `#45`)

- **Status:** `PROPOSED / DEFERRED` (requires explicit user ABI approval)
- **Current code evidence (`6c909ff`):**
  - Already implemented internally in C++:
    - `PagedKvCache::set_seq_isolation_domain()` (`zwaan_paged_kv.h:308`, `zwaan_paged_kv_seq.cpp:363-379`, rejects reserved `"__private_seq_"` prefix at `:369-372`, rejects mutation after `n_used > 0` at `:373-376`).
    - `PagedKvCache::seal_seq_prefix()` (`zwaan_paged_kv.h:335`, `zwaan_paged_kv_share.cpp:297-313`, two-phase validation).
    - `PagedKvCache::attach_cached_prefix()` (`zwaan_paged_kv.h:337`, `zwaan_paged_kv_share.cpp:453-549`, returns miss immediately if `isolation_domain.empty()` at `:469-473`).
    - `Qwen2Runner` wrappers (`zwaan_qwen2_lifecycle_seq.cpp:384-483`) enforce atomic KV+recurrent checks on hybrid models.
  - **Absent from `include/zwaan_engine.h`**, blocking HTTP cross-request prefix reuse in `zwaand` (`RequestSpec.isolation_domain = None` default; Z7.4a only forks live same-domain sequences via `zwaan_seq_fork_prefix`).

### Proposed Additive Contract (Do Not Add Until Approved)
- `zwaan_seq_set_isolation_domain(ctx, seq_id, domain_utf8)` — `NULL` or empty resets to private per-`(seq_id, seq_gen)` domain (**private-by-default**); rejects `"__private_seq_*"` and refuses changes once sequence owns KV/recurrent state.
- `zwaan_seq_seal_prefix(ctx, seq_id, prefix_len)` — seals validated prefix blocks (`ref_count` retained independently of sequence destruction so unreferenced sealed blocks survive until LRU eviction). Hybrid models require exact checkpoint boundary (`zwaan_qwen2_lifecycle_seq.cpp:423-427`).
- `zwaan_seq_attach_cached_prefix(ctx, seq_id, tokens, n_tokens, out_reused_tokens)` — matches all 14 `PrefixIdentity` fields (`zwaan_paged_kv_share.cpp:41-56`) including verified full `model_sha256` (never `sampled-fp-v1`) and `tokenizer_sha256`. On checksum mismatch, returns error and leaves sequence empty (cache-miss/reject over corrupt reuse).

### Security & Isolation Invariants
- Default `isolation_domain` MUST remain `None` / private in `zwaand`, Rust SDK, and C ABI.
- Cross-tenant reuse is forbidden unless an operator explicitly assigns identical non-reserved domain tokens.
- Exported metrics must report cold vs warm TTFT, `compatible_hits`, `hash_collisions`, and `amortized_e2e_ratio_vs_cold` without leaking tenant domain names.

---

## RFC-Z9-ABI-03 — Deferred Persistent KV & Hybrid-State Serialization (`ABI-GATE-03`, Issue `#31`)

- **Status:** `BLOCKED / DEFERRED` — **do NOT freeze on-disk format or design ABI signatures now.**
- **Blocking dependencies:** `#26` (multi-architecture native graphs), `#27` (hybrid/recurrent state semantics), and **Z8 hybrid/format stabilization** (`docs/development/z7-sprint-summary.md:7,53`, `docs/plans/z7-architecture-contracts.md:19,172`).
- **Existing internal foundation (`6c909ff`):** `StateCompatDescriptor`, `AttentionExecSemantics`, `RecurrentStateSchema`, and `evaluate_state_compatibility()` (`engine/include_internal/zwaan_state_compat.h:43-217`).

### Mandatory Boundary Principles (Reserved for Post-Z8 Design)
1. **Versioned compatibility manifest:** Persist format version, verified full `model_sha256` (refuse unverified `sampled-fp-v1`), `tokenizer_sha256`, `arch_kind`, `rope_config`, `adapter_id`, KV dtypes/block size/hetero layout digest, `AttentionExecSemantics` (note `effective_accum = Unknown` on GPU FA at `zwaan_qwen2_create.cpp:230-232`), `RecurrentStateSchema` + `layer_map_digest`, and integrity checksums.
2. **Atomic write & crash recovery:** Write temp file + fsync + atomic rename; partial/truncated files discarded cleanly.
3. **Bounded deserialization & cache-miss-over-invalid-load:** Enforce strict byte/element/block count limits before allocating; any version, checksum, or compatibility mismatch returns a typed miss/incompatibility status rather than corrupting state.
4. **Logical identity != physical tier:** Moving checksum-verified bytes between disk/host/GPU preserves validity; changing quant/layout/kernel semantics invalidates it (`zwaan_state_compat.h:176-183`).
5. **Quotas & tenant isolation:** Per-domain storage quotas, LRU eviction, zero cross-tenant reads, and OS-permissioned directories (cached KV encodes user prompt content).

---

## RFC-Z9-ABI-04 — Opt-In Additive C ABI v2 Multi-Device Surface

- **Status:** `PROPOSED / DEFERRED` (requires explicit user approval; `47/47` v1 ABI untouched)
- **Constraint:** Never append fields to existing v1 POD structs (`zwaan_model_params_t`, `zwaan_context_params_t`, `zwaan_device_info_t`, `zwaan_telemetry_t`) under `ZWAAN_ENGINE_ABI_VERSION == 1u` (`z7-architecture-contracts.md:174`).

### Candidate Additive Surface (v2 Design Sketch — Not Frozen)
1. **Extended topology query (`zwaan_engine_query_topology_v2`):** Returns per-device `device_key`, `pci_bus_id`, `uuid` (scrubbable), `vendor_id`, `device_id`, `numa_node`, `pcie_max_speed_gts`, `pcie_max_width`, `memory_kind`, `total_bytes`, `free_bytes`, `ctx_init_reserve_bytes`, plus directed pairwise link edges (`kind`, `p2p_state`, `bw_basis`, `unidirectional_bw_gbs`).
2. **Explicit multi-device placement descriptor (`zwaan_placement_plan_v2_t`):** Array of `(device_key, role, layer_ranges[], expert_shard_range, kv_owner_flag, local_vram_budget_bytes, local_reserve_bytes)` + `strategy` (`single`, `pp`, `tp`, `ep`, `hybrid_cpu_gpu`) + `allow_pageable_staging_fallback`. Single-device callers continue using v1 with zero changes.
3. **Per-device telemetry array (`zwaan_context_get_device_telemetry_v2`):** Per-device `free_vram_bytes`, `total_vram_bytes`, `pool_active_bytes`, `kv_bytes`, `xfer_d2h_bytes`, `xfer_h2d_bytes`, `xfer_p2p_bytes`, `cross_backend_host_sync_count`, `staging_fallback_count`.
4. **Coexistence rule:** Both v1 (`ZWAAN_ENGINE_ABI_VERSION = 1u`, `47` symbols) and opt-in v2 exports can live behind distinct `struct_size` + `abi_version` checks or a separate `zwaan_engine_v2.h` header, preserving backward compatibility for all v1 Rust/Python/C callers until a deliberate major transition.

---

## Issue `#44` Remaining Scope Reconciliation

From `z77-to-z9-issues.json` (`#44`, `priority: p3-low`, `target_sprint: Z9`). **Competitive research notes are owned by `z10a` (`docs/research/**`) and are intentionally NOT duplicated here.**

| `#44` Sub-Topic | Current Status (`6c909ff`) | Z9 Disposition & Cross-Ref |
|---|---|---|
| **Multi-GPU / distributed serving design** | No distributed runtime exists; single-GPU `Qwen2Runner` only | **Addressed in design** by Z9.0–Z9.4 docs (`z9-topology-and-placement.md`, `z9-execution-and-distributed.md`). Physical execution gated on multi-GPU host (`NOT_TESTED`). |
| **Speculative decoding (MTP / draft models)** | `adaptive_mtp` rejected in G3 ABI (`zwaan_native_abi_lifecycle.cpp:504-507`); prior handoff note recorded DDR4 MoE regression caution (`-10..-19%`) | Re-evaluate empirically only on native hybrid/MoE graphs with matched accept-rate + wall-clock net-speedup proof (cross-ref `z10a` research). |
| **Structured outputs (grammar / JSON schema)** | Not implemented in native runtime or `zwaand` | Candidate Z9+ / serving parity task (`#45`): constrain logits via token-mask hook without breaking single-GPU fast greedy when unconstrained; zero new mandatory Python/C deps. |
| **Deeper ported MoE execution research** | Z4 P3 streamer + Z6.2 `ExpertCache` exist internally; C ABI G3 blocks `n_cpu_moe`/`tensor_overrides`/`P3` | Blocked behind G4 MoE ABI wiring (`#28`/`#96`) and Benny Labs §9.3 4-way generalization validation (cross-ref `z10a` research). |

---

## Z7.7, Z8 & Hardware Coordination Dependencies

| Dependency | Owner / Issue | Exact Location (`6c909ff`) | Impact on Z9 |
|---|---|---|---|
| `InstanceLock` / `flock` `Drop` race | `z77-fix` (Wave 1) | `rust/crates/zwaand/src/lock.rs:15-87` | Must land before running multi-worker local `zwaand` processes or distributed coordinator tests on macOS/POSIX. |
| `ram_reserve=99999` / `vram_reserve_mib=999999.0` `READY_UNEXPECTED` admission | `z77-fix` (Wave 1) | `rust/crates/zwaand/src/inprocess_plan.rs:547` | Affects fail-closed local reserve semantics inherited by multi-GPU per-device reserve admission. |
| Non-FA (`flash_attn=false`) masked-hole drift (`B_matched_prefix_fa_off`, `15/16`, `max_abs=0.4457`) | `z77-fix` (`#30`) | Paged KV non-FA path | Must resolve/characterize before enabling paged KV prefix sharing across heterogeneous backends lacking FlashAttention. |
| **G4 MoE ABI wiring** | `#28`, `#96` + Z8 | `engine/src/zwaan_native_abi_lifecycle.cpp:343-346,500-503`; `zwaan_paged_kv_caps.cpp:120-123` | Blocks exposing `n_cpu_moe`, `tensor_overrides`, `P3`, and MoE `PagedKvCache` behind `zwaand` or Z9 multi-GPU ExpertSplit. |
| **Z8 hybrid, tokenizer & format stabilization** | Z8 (`#26`, `#27`) | Z8 graph/format worktrees (separate ownership) | Prerequisite for `RFC-Z9-ABI-03` (`#31` persistent KV/hybrid serialization) and multi-node model identity checks across new architectures. |
| **Mixed KV dtype dispatch mismatch** | Audit finding (§1.9) | `engine/src/zwaan_qwen2_runner.cpp:263` vs `zwaan_qwen2_create.cpp:144-145` | Align `resolve_attention_dispatch()` with `evaluate_paged_kv_capabilities()` before expanding heterogeneous KV placement. |
| **Physical multi-GPU & `c=8/16/32` hardware gate** | `#42` / `release-strategy-v3.md §5` | External HW / Colab (`tools/validation/z9_external_hw_kit.py`) | Required before lifting `NOT_TESTED` status on any multi-GPU, P2P, NVLink, ROCm, Metal, Vulkan, or `8–80 GB` serving claim. |
