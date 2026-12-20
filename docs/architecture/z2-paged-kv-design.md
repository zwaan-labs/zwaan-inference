# Z2.0 Architecture — Heterogeneous Paged KV Cache, Ownership, Reuse & Migration

- **Status:** Audited Z2 implementation specification (`v0.1.0-alpha.4` candidate; base `2597cb2a`)
- **Scope:** Dense native Qwen2 engine (`libzwaan_native_{core,runtime,engine}.so`, zero `libllama`). Contiguous `NativeKvCache` remains intact and default as the verified differential oracle.

## 1. Separated Concepts

| Concept | Definition | Never Conflated With |
| --- | --- | --- |
| Logical position (`pos`) | Token offset `0, 1, 2, ...` inside a sequence's own logical context | Physical slab row index |
| Logical block size (`block_size`, `B`) | Runtime-configured tokens per KV block (e.g., `16`, `32`, `64`; never hardcoded globally) | Attention kernel tile size or GGML tensor padding |
| Physical slab slot (`tier`, `slot`) | Fixed-capacity row range `[slot * B, (slot + 1) * B)` in a tier's per-layer K/V tensors | Sequence ownership |
| Attention tile / GGML pad | Backend kernel alignment (contiguous oracle rounds KV length to `kKvPadQuantum = 256`; paged CUDA slab capacity + active `n_kv` read length round to `256` only when `use_gpu_kv && use_flash_attn_` to satisfy `ggml-cuda` `FATTN_KQ_STRIDE = 256` in `1579b02`, NOT a hardware-universal constant) | Model-state reuse boundary |
| Empirical reuse boundary | Observed token-by-token prefix length at which reused state matches cold execution within tolerance | Nominal `B` or external reports (never hardcode `784`) |

## 2. Ownership & Handle Safety

- **Logical handle:** `BlockHandle { uint32_t id; uint32_t generation; }`. `generation == 0` is invalid; every allocate/reclaim bumps `generation` (wrapping skips `0`). Every lookup validates `id < blocks_.size()`, `generation == blocks_[id].generation`, and `state != Free`.
- **State machine:**
  - `Free`: unowned, zero `ref_count`, zero `exec_pins`, not present in any sequence table or prefix index.
  - `PrivateWritable`: `ref_count == 1`, owned by a single sequence, mutable at positions `[0, B)`.
  - `SharedImmutable`: `ref_count >= 1` (or `0` while retained only in the evictable LRU prefix cache with `prefix_key` bound), content immutable. Appending inside a shared partial block (`valid_tokens < B`) MUST trigger copy-on-write (`COW`) rather than mutating the shared slot.
  - `Migrating`: single authoritative `tier` remains unchanged until destination copy and **post-transfer destination checksum verification** succeed (on checksum mismatch, destination slot is freed, `mig_prev_state` is restored, `mig_pending` is cleared, and `mig_failures` increments). `release_block_locked` preserves `BlockState::Migrating` while `mig_pending` is true; `destroy_seq`, `reset_seq`, and `rollback_seq_range` reject `mig_pending` blocks. Note: internal `PagedKvCache::migrate_block` supports an internal `async_transfer` flag with event completion via `complete_migration`; the **public C ABI `zwaan_kv_migrate_seq` is strictly synchronous** (blocks until transfer and verification complete before returning).
- **Execution lifetime pins (`exec_pins`):** Incremented for every physical block referenced by a queued compute graph or transfer; decremented only after backend stream/event completion (`ggml_backend_sched_synchronize` / `ggml_backend_event_synchronize`). Eviction, reclaim, and demotion strictly reject any block with `exec_pins > 0`.
- **Checked arithmetic:** All byte/slot calculations use overflow-safe `size_t` / `uint64_t` multiplication checks. `ref_count` checks overflow (`UINT32_MAX`) and underflow (`0`) explicitly.

## 3. Prefix Identity, Isolation & Copy-on-Write

- **`PrefixIdentity`:** Includes `isolation_domain`, `model_sha256` (or explicit fallback tag if caller omits SHA), `model_revision`, `arch_kind`, `rope_config`, `adapter_id`, `exec_config`, `type_k`, `type_v`, `block_size`, `pos_start`, and exact cumulative `token_ids[0 .. pos_start + valid_tokens)`.
- **No text equality, no hash-only reuse:** Buckets store a 64-bit hash for indexing and MUST verify full field-by-field `operator==` on lookup so hash collisions never allow cross-prefix contamination.
- **Tenant / isolation default:** When `isolation_domain` is empty, cross-request/cross-sequence automatic prefix cache reuse is **disabled by default** (each sequence receives a reserved private domain prefixed `"__private_seq_"`; callers calling `set_seq_isolation_domain` cannot spoof `"__private_seq_"`). Explicit `fork_seq_prefix` supports nested private forks (`0 -> 1 -> 2`) within the private namespace while preserving the original seal key and verifying all non-domain identity fields.
- **Public ABI scope (explicit fork only):** The public C ABI exposes **explicit sequence-to-sequence prefix forking** (`zwaan_seq_fork_prefix`). Automatic cross-request prefix cache lookup (`attach_cached_prefix` / `isolation_domain`) is internal-only and not exposed on the C ABI in Z2.
- **COW protocol (full & partial blocks):**
  1. Allocate fresh `PrivateWritable` block in the same tier (deterministic alloc failure leaves original shared block and sequence untouched).
  2. Copy `[0, valid_tokens)` K and V bytes across all `n_layers` from `src` slot to `dst` slot (copy failure releases `dst`, leaves `src` intact).
  3. Atomically swap the sequence's block-table entry to `dst` and decrement `src.ref_count` (never frees `src` while other readers remain).

## 4. Heterogeneous Residency & Migration (`KvTier::Gpu` <-> `KvTier::Host`)

- Two explicit physical slab pools backed by `ZwaanBufferPool` (`ContextMutableGpu`, `ContextMutableHost`) with identical `type_k` / `type_v` representation (zero silent precision conversion, zero silent context truncation):
  - **Tier `Gpu`:** allocated on dynamically discovered `gpu_device` (no hardcoded device indices/names/VRAM sizes) with explicit `gpu_blocks` budget.
  - **Tier `Host`:** allocated on CPU host memory (optionally using pinned host staging via `ggml_backend_dev_host_buffer_type` when supported) with explicit `host_blocks` budget.
- **Direct slab-row scatter with dense contiguous-prefix view (NOT block-table paged attention):**
  - Graph inspection on 24-layer `Qwen2.5-0.5B-Instruct` confirms `SET_ROWS=48`, `GET_ROWS=3` (embedding + output IDs only), `FLASH_ATTN=24`, `CPY/DUP=0`, `CONT=0`.
  - `Qwen2Runner` scatters new K/V directly into `physical_slot = slot * B + (pos % B)` via `ggml_set_rows` using `inp_kv_idxs` (no KV gather/copy into a contiguous buffer).
  - Attention reads a contiguous slab prefix view `[0 .. align256(max_phys_row_seen))` (rounded to `256` rows on CUDA FlashAttention only) with a dense `KQ_mask` restricting each query row to that sequence's logical positions `[0 .. pos]`. Because attention still scans up to `max_phys_row_seen` rather than gathering arbitrary block indices through a block-table kernel, **this is direct paged storage access / slab-row scatter, NOT true block-table paged attention**.
  - Any active-batch block residing on `Host` is explicitly and **synchronously** promoted to `Gpu` (after pinning already-resident GPU blocks so intra-batch promotion cannot evict siblings; failing cleanly with `OutOfMemory` if the active working set exceeds `gpu_blocks`) before graph launch.
  - Budget accounting: `gpu_bytes_total` / `host_bytes_total` track reserved slab bytes plus Hadamard rotation buffers (`rot_handles_`), distinct from live block occupancy (`physical_kv_bytes_used`) and logical sequence bytes (`logical_kv_bytes`). Total process memory also includes compute workspace (`ws_gpu`/`ws_cpu`), host staging, and backend allocator overhead.

## 5. Minimal Additive Public C ABI v1 Contract

Keep `ZWAAN_ENGINE_ABI_VERSION = 1u`, SONAME `1.0.0`, and all `41` existing `zwaan_*` symbols/struct layouts completely unchanged (`46` symbols in `v0.1.0-alpha.4`; `47` on `sprint/z3-continuous-batching` adding read-only `zwaan_context_get_exec_stats`). Add opt-in paged KV APIs only (zero `llama_*` / `ggml_*` types):

- `zwaan_paged_kv_params_t` + `zwaan_paged_kv_default_params()`
- `zwaan_context_create_paged(model, ctx_params, paged_params, out_ctx)`
- `zwaan_seq_fork_prefix(ctx, src_seq_id, dst_seq_id, prefix_len, out_reused_tokens)` (explicit seq-to-seq fork; `prefix_len == -1` forks full source; no automatic cross-request prefix caching)
- `zwaan_paged_kv_stats_t` + `zwaan_kv_get_paged_stats(ctx, out_stats)`
- `zwaan_kv_migrate_seq(ctx, seq_id, target_tier)` (`0 = host`, `1 = gpu`; **strictly synchronous**)
- `zwaan_exec_stats_t` (`112` B) + `zwaan_context_get_exec_stats(ctx, out_stats)` (Z3 read-only additive export: workspace, graph builds/reuses, sync calls, last outputs)

## 6. Compatibility Matrix & Physical-Tier Invariance (Z3 Addendum Audit)

| Dimension | Enforcement | Notes |
| --- | --- | --- |
| Model instance & weight identity | Structural (single `NativeModel` context) + `PrefixIdentity.model_sha256`/`model_revision` | Impossible to mix weights inside one context; explicit fields required for future Z7 persistence |
| Architecture & RoPE config | Structural + `PrefixIdentity.arch_kind`/`rope_config` | Checked field-by-field in `operator==` |
| Tokenizer identity | Structural (immutable tokenizer attached to `NativeModel`) | Must be explicitly encoded in future Z7 persistent manifest |
| Exact prefix token IDs | Explicit (`PrefixIdentity.token_ids` + `core.rs` `fork_from_req` slice equality) | Hash used only as bucket key; never hash-only equality |
| KV dtype / layout / context / adapter | Structural (immutable context slab) + `PrefixIdentity.{type_k,type_v,block_size,exec_config,adapter_id}` | Zero silent precision downgrade; incompatible layout rejected |
| Sequence generation & lifetime | Explicit (`BlockHandle.generation`, `SeqSlot.generation`, `seq_owner_gen`) | Stale handles / reclaimed parents rejected |
| Isolation domain | Explicit (`"__private_seq_"` reserved; `fork_from_req` requires matching `isolation_domain`) | Cross-tenant automatic caching disabled by default |
| Physical placement (`Gpu` vs `Host`) | Intentionally **excluded** from `PrefixIdentity` | Lossless `Gpu<->Host` migration preserves seal validity & checksum (`test_zwaan_paged_kv` verified) |

Z3 follow-up fixes landed on `sprint/z3-continuous-batching`: explicit `PagedBlockInfo.has_checksum` flag (replacing `checksum != 0` sentinel), duplicate `(seq_id, pos)` rejection in `PagedKvCache::prepare_batch_write`, single-lock `seq_block_slots` snapshot + coalesced `std::memset` mask fill in `Qwen2Runner::fill_paged_mask_rows`, canonical explicit-seed PCG32 `stream_seq = 1u`, and dynamic `default_test_threads()`. Note: `zwaan_qwen2_graph.cpp` still performs direct slab-row scatter with dense `KQ_mask` (NOT block-table paged attention); `zwaan_kv_migrate_seq` remains strictly synchronous; `paged_kv=false` stays default.

## 7. Deferred / Non-Goals

- Contiguous `NativeKvCache` remains the default differential oracle; `paged_kv=false` default.
- Automatic global cross-request prefix caching, block-table paged attention, async request-level migration, `Z4` hybrid/recurrent state graphs, `Z5` adaptive planner, `Z6` CUDA Graph dynamic-shape bucketization, `Z7` persistent state serialization, `Z8` packed cache formats, and `ARGUS_*` shims remain deferred. `Q4_0` KV stays strictly `EXPERIMENTAL`.
