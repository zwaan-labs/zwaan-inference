# 01b — Zwaan Native Engine & Backends Atlas

> **Snapshot**: `wt-zwaan-z10a-research` (`origin/main @ 6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b`).
> **Product / ABI**: `0.1.0-beta.5` / ABI `v1` (`SOVERSION 1`) — `engine/CMakeLists.txt:3-6`, `include/zwaan_engine.h:78-80`.
> **Scope**: Subsystems **4–21 (C++)**, **24 (C++)**, **26 (C++)**, **27 (C++)**. See `01-architecture-atlas.md` for end-to-end Mermaid diagrams & the full 47-row C ABI table; see `01a-atlas-control-plane-and-serving.md` for Subsystems 1–3, 8(Rust), 10(Rust), 22–25, 26–27(CP).
> **Evidence tags**: all `file:line` citations come from direct in-session inspection at `6c909ff7`; uninspected items carry `[UNCHECKED]`. Active wave impacts carry `[RE-AUDIT AFTER Z7.7/Z8/Z9: ...]`.

---

## Near-1000L File Watchlist (`wc -l`, `engine/` + `include/`)

Total across `engine/` + `include/` + CMake: `41,979L` (CMake hard-ceiling target: `< 1000L`; refactor threshold: `800L`).

| Lines | File | Lines | File |
|---:|---|---:|---|
| 992 | `engine/src/zwaan_qwen2_lifecycle_seq.cpp` | 857 | `engine/src/zwaan_moe_streamer.cpp` |
| 966 | `engine/src/zwaan_gguf_loader.cpp` | 851 | `engine/src/llama_ref_lifecycle.cpp` |
| 929 | `engine/src/zwaan_arch_desc.cpp` | 838 | `engine/src/zwaan_ple_storage.cpp` |
| 900 | `engine/src/zwaan_moe_split_hybrid.cpp` | 834 | `engine/src/zwaan_tokenizer.cpp` |
| 892 | `engine/src/zwaan_kv_cache.cpp` | 832 | `engine/src/zwaan_paged_kv_alloc.cpp` |
| 879 | `engine/src/zwaan_qwen2_create.cpp` | 831 | `engine/include_internal/zwaan_admission.h` |
| 874 | `engine/src/zwaan_moe_split_prefill.cpp` | 815 | `engine/src/zwaan_qwen2_graph.cpp` |
| 873 | `engine/src/zwaan_qwen2_eval.cpp` | 807 | `engine/src/zwaan_recurrent_state.cpp` |
| 863 | `engine/include_internal/zwaan_platform.h` | 1176 / 1005 | `tests/cpp/test_zwaan_z4_hybrid.cpp` / `test_zwaan_z43_moe_qsa.cpp` (exceed 1000L) |

---

## Subsystem 4 — Model Loader

### Module Card: `zwaan_gguf_loader.{h,cpp}` (306L / 966L) `[RE-AUDIT AFTER Z8: WATCHLIST-01 near-1000L ceiling]`
- **Purpose**: Safe callback-driven GGUF container parser, multi-shard validator, mmap/positional shard reader, and DoS guard without libllama.
- **Inputs / Outputs**: Path(s) -> `NativeGgufModel` holding KV map, `TensorDesc` table, shard descriptors, optional mmap bases & borrowed fds.
- **Dependencies**: `ggml-base` (`gguf_init_from_callback`), `zwaan_gguf_internal.h`, `zwaan_platform.h`.
- **Invariants**: 24B header pre-flight (`zwaan_gguf_loader.cpp:161-182`); DoS caps (`zwaan_gguf_loader.h:52-56`: 1M KV/tensors, 256 MiB header, 1 MiB align, 64 shards); post-parse overlap/alignment/nbytes check (`zwaan_gguf_loader.cpp:207-353`); split pattern `*-00001-of-0000N.gguf` (`zwaan_gguf_loader.cpp:392-451`).
- **Memory Ownership**: Owns shard fds/handles & optional read-only mmaps; secondary shard `gguf_context` freed immediately after merge (`zwaan_gguf_loader.cpp:664`).
- **Runtime Cost**: Startup-only; 64 KiB read-ahead `PreadState` (`zwaan_gguf_loader.cpp:64-127,194`). `read_shard_slice_no_rss` (`zwaan_gguf_loader.cpp:769`) bypasses mmap on raw slice reads.
- **Failure Modes**: Truncated/corrupt header, offset overflow, overlapping tensors, missing shard, >64 shards -> `LoaderError` (no abort).
- **Tests**: `tests/cpp/test_zwaan_native_loader.cpp` (not in `tests/cpp/CMakeLists.txt`), `test_zwaan_loader_diff.cpp` (not in CMake).
- **Technical Debt**: 966L near 1000L ceiling; split multi-shard + `no_rss` reader into a helper TU.
- **Cross-Platform Behavior**: Positional fd reads + mmap via `zwaan_platform.h` (`[UNCHECKED]` Win32 long-path behavior inside loader itself).

### Module Card: `zwaan_weight_loader.{h,cpp}` (256L / 690L) `[RE-AUDIT AFTER Z8: #28/#96 G3/MoE/P3; BRANCH-PLE-01 @ f2b3614]`
- **Purpose**: Materializes GGUF tensors onto GPU buffers, optional `CPU_REPACK` anon buffers, or zero-copy CPU mmap views; binds deferred PLE table descriptors header-only.
- **Inputs / Outputs**: Model path + `WeightMaterializeOptions` (`n_gpu_layers`, `gpu_device`, `use_mmap`) -> `NativeWeightModel`.
- **Dependencies**: `zwaan_gguf_loader`, `zwaan_arch_desc`, `zwaan_repack_loader`, `zwaan_admission.h`, `zwaan_residency`, `ggml-backend`.
- **Invariants**: Reverse-destruction member order (`zwaan_weight_loader.h:228-235`); deferred PLE table avoids touching multi-GiB tensor pages (`zwaan_weight_loader.cpp:65-107,243-262`); GPU chunk packing enforces VRAM admission + rollback (`zwaan_weight_loader.cpp:456-569`).
- **Memory Ownership**: Owns `ggml_context`, GPU/CPU `ggml_backend_buffer_t`, `NativeGgufModel` mappings, and repacked anon buffers.
- **Runtime Cost**: Startup-only; zero-copy `ggml_backend_cpu_buffer_from_ptr` per shard (`zwaan_weight_loader.cpp:582-622`); pressure-gated page-cache reclaim (`zwaan_weight_loader.cpp:668-677`).
- **Failure Modes**: Unsupported arch, VRAM/RAM admission rejection, buffer alloc failure -> clean partial rollback + error string mapped to `zwaan_status_t`.
- **Tests**: `tests/cpp/test_zwaan_g3_m1_weights.cpp` (not in CMake), `test_zwaan_z4_architectures.cpp` (CMake).
- **Technical Debt**: Coupled to `zwaan_native_abi_lifecycle.cpp:387-400` substring matching (`"unsupported"`, `"admission rejected"`, `"allocation failed"`) instead of typed error enum.
- **Cross-Platform Behavior**: Uses `zwaan_residency.cpp` reclaim (Linux `MADV_COLD`+`MADV_DONTNEED`+`fadvise`, macOS `MADV_FREE`, Win32 no-op).

### Module Card: `zwaan_repack_loader.{h,cpp}` (89L / 406L) `[RE-AUDIT AFTER Z8: #28/#37 CPU repack]`
- **Purpose**: Optional host-RAM repacking of routed MoE `*_exps.weight` tensors into GGML `CPU_REPACK` layout (e.g. `Q4_0_8x8` / `Q4_K` interleaved).
- **Inputs / Outputs**: `NativeGgufModel` + host memory snapshot + layer list -> repacked CPU buffers or fallback to mmap.
- **Dependencies**: `zwaan_cpu_isa`, `zwaan_admission.h`, `ggml-backend`.
- **Invariants**: Env-gated `ZWAAN_CPU_REPACK=1`, default OFF (`zwaan_repack_loader.cpp:199-204`); `Q4_0`/`Q4_K` `*_exps.weight` only (`Q2_K` rejected, `zwaan_repack_loader.cpp:47-59`); `is_host_or_cpu_repack_buffer` handles GGML `CPU_REPACK` `.is_host == nullptr` (`zwaan_repack_loader.h:35-44`).
- **Memory Ownership**: Allocates anonymous `CPU_REPACK` backend buffers owned by `NativeWeightModel`.
- **Runtime Cost**: Startup parallel repack after serial tensor #0 rollback probe (`zwaan_repack_loader.cpp:296-356`); dynamic headroom plan (`:126-187`).
- **Failure Modes**: Low headroom / OOM / `MidLoopRollback` (`zwaan_repack_loader.cpp:297,401`) drops all repacked buffers and falls back to zero-copy mmap.
- **Tests**: `tests/cpp/test_zwaan_repack_loader.cpp` (CMake), `test_zwaan_repack_rollback.cpp` (CMake).
- **Technical Debt**: Hardcoded quant allowlist (`Q4_0`/`Q4_K`); does not persist repacked cache to disk.
- **Cross-Platform Behavior**: Requires `supports_cpu_repack() = avx2 || avx512f || neon` (`zwaan_cpu_isa.h:52-54`).

---

## Subsystem 5 — GGUF Metadata Handling

### Module Card: `zwaan_gguf_kv.cpp` (410L) & `zwaan_gguf_internal.h` (39L) `[RE-AUDIT AFTER Z8: #51 MLA, #53 MXFP4/sinks/LongRoPE, #55 looped/HC]`
- **Purpose**: Type-safe GGUF metadata extraction into typed model config structs without risking `GGML_ABORT` on mismatched KV types.
- **Inputs / Outputs**: `gguf_context *` -> `GgufMetadata` (arch params, MLA ranks, HyperConn, QSA indexer, PLE metadata, tokenizer KV).
- **Dependencies**: `ggml-base`, `zwaan_gguf_internal.h`.
- **Invariants**: Every `safe_kv_*` validates GGML KV type before calling `gguf_get_val_*` (`zwaan_gguf_kv.cpp:15-159`). Parses `kv_lora_rank`/`q_lora_rank` (`:231-232`), `hc_count`/`hc_low_rank` (`:257-258`), `indexer_*` (`:259-264`), `ple.*` (`:265-281`).
- **Memory Ownership**: Copies strings/arrays into value-owned `std::string`/`std::vector` inside `GgufMetadata`.
- **Runtime Cost**: Startup-only; O(K) metadata keys.
- **Failure Modes**: Missing required key or type mismatch -> `std::nullopt` or loader error (never aborts).
- **Tests**: Covered indirectly by `test_zwaan_native_loader.cpp` and `test_zwaan_z4_architectures.cpp` (CMake).
- **Technical Debt**: MLA/MXFP4/LongRoPE keys parsed or partially stubbed here while rejected downstream in `zwaan_arch_desc.cpp`.
- **Cross-Platform Behavior**: Pure endian-safe GGML KV reads; platform-independent.

### Module Card: `zwaan_gguf_digest.{h,cpp}` (72L / 485L)
- **Purpose**: Self-contained FIPS 180-4 SHA-256 and identity fingerprinting for prefix cache / checkpoint safety without OpenSSL.
- **Inputs / Outputs**: Shard path/fd + size -> full `model_sha256` (`<=64 MiB`), else 4×4 KiB `sampled_fingerprint` (`zwaan_gguf_digest.h:54-64`, `zwaan_gguf_digest.cpp:185,258-285`), plus `instance_scoped_id` (`:89-99,314-320`).
- **Dependencies**: `zwaan_platform.h`, C++17 stdlib.
- **Invariants**: Per-call `(dev, ino, size, mtime)` validation via `fstat(fd)` + `stat(path)` (`zwaan_gguf_digest.cpp:101-153`); never promotes sampled fingerprint into `model_sha256` (`zwaan_qwen2_create.cpp:153-170`).
- **Memory Ownership**: Stateless value outputs + small local buffers; zero global mutable state beyond `[UNCHECKED]` cache guard.
- **Runtime Cost**: Startup-only; ~16 KiB positional reads for multi-GiB GGUFs.
- **Failure Modes**: File replaced/unverified mid-session -> falls back to unique `instance_scoped_id` (prevents cross-model prefix aliasing).
- **Tests**: `[UNCHECKED]` dedicated digest unit test not listed under `tests/cpp/` filenames; exercised via `zwaan_qwen2_create.cpp` / `test_zwaan_paged_kv.cpp` (`[UNCHECKED]`).
- **Technical Debt**: Duplicates SHA-256 helper if Rust side also computes hashes (`[UNCHECKED]` `01a`).
- **Cross-Platform Behavior**: POSIX `fstat`/`stat` file identity; Windows file-index path `[UNCHECKED]`.

---

## Subsystem 6 — Architecture Dispatch

### Module Card: `zwaan_arch_desc.{h,cpp}` (313L / 929L) `[RE-AUDIT AFTER Z8: #26/#37/#51/#52/#53/#55]`
- **Purpose**: Validates and populates `ModelArchDesc` across 16 `ArchKind` values (`zwaan_arch_desc.h:19-37`), rejecting unsupported model families fail-closed.
- **Inputs / Outputs**: `GgufMetadata` + tensor descriptors -> `ModelArchDesc` (head dims, RoPE, SWA, MoE, norms, softcaps, KV sharing).
- **Dependencies**: `zwaan_gguf_kv`, `zwaan_arch_hybrid_desc`, `ggml-base`.
- **Invariants**: Rejects `GGML_TYPE_MXFP4` (`zwaan_arch_desc.cpp:49-51,352`), `mamba/rwkv/jamba/falcon-h1/nemotron-h` (`:342-346`), MLA (`:348,376-389`), `openai-moe` (`:351-354`), grouped MoE `expert_group_count > 1` (`:400-403`). Sets `n_layer_kv_from_start` (`:629-635`); **no `prune_shared` logic (`#52`)**.
- **Memory Ownership**: Pure value descriptor owned by `NativeWeightModel`.
- **Runtime Cost**: Startup-only; O(layers).
- **Failure Modes**: Unsupported arch/quant/tensor layout -> explicit error string propagated to `ZWAAN_STATUS_UNSUPPORTED`.
- **Tests**: `tests/cpp/test_zwaan_z4_architectures.cpp` (CMake).
- **Technical Debt**: 929L near 1000L ceiling; **stale error strings**: `:357` omits `gemma4 moe`/`qwen35*`/`qwen4exp`; `:398` says "only gemma4 dense" while `:410` allows `Gemma4Moe`.
- **Cross-Platform Behavior**: Pure C++17; platform-independent.

### Module Card: `zwaan_arch_hybrid_desc.cpp` (508L) `[RE-AUDIT AFTER Z8: #27 real hybrid ckpts]`
- **Purpose**: Validates hybrid architectures (Qwen3.5, Qwen3Next, Qwen4Exp), sets recurrent layer sentinel, Qwen4 HyperConn/QSA/1-layer PLE n-gram specs, and `RecurrentStateSchema`.
- **Inputs / Outputs**: `GgufMetadata` + `ModelArchDesc` -> populated hybrid fields + FNV-1a `layer_map_digest` (`zwaan_arch_hybrid_desc.cpp:285-318`).
- **Dependencies**: `zwaan_arch_desc.h`.
- **Invariants**: Recurrent layers mark `kv_source_layer = -2` (`:171-178`); Qwen4 HC/QSA/1-layer PLE validated (`:187-283`); hybrid also rejects `GGML_TYPE_MXFP4` (`:27`).
- **Memory Ownership**: Value fields inside `ModelArchDesc`.
- **Runtime Cost**: Startup-only; O(layers).
- **Failure Modes**: Inconsistent recurrent/attention map or >1 PLE layer -> fail-closed descriptor error.
- **Tests**: `tests/cpp/test_zwaan_z4_hybrid.cpp` (CMake, 1176L).
- **Technical Debt**: Real-checkpoint validation for Qwen3-Next/Mamba/RWKV7 pending (`Z8 #27`).
- **Cross-Platform Behavior**: Pure C++17; platform-independent.

### Module Card: `zwaan_arch_ops.{h,cpp}` (96L / 283L)
- **Purpose**: Shared GGML graph-building primitives (norms, QK-norm, RoPE Normal/NeoX/Imrope, softcap, Hadamard rotation, gated activations, dense/MoE FFN).
- **Inputs / Outputs**: `ggml_context *` + input tensors + `LayerWeights` -> output `ggml_tensor *`.
- **Dependencies**: `zwaan_arch_desc.h`, `ggml`.
- **Invariants**: `build_moe_ffn` supports `ggml_mul_mat_id_ext` for `down_exps.scale` (`zwaan_arch_ops.cpp:247-249`) and expert tensor overrides for streaming (`:227-231`).
- **Memory Ownership**: Allocates graph metadata nodes inside caller's `ggml_context`.
- **Runtime Cost**: Graph-build time only; emits fused/native GGML ops.
- **Failure Modes**: Null/invalid tensor shapes fail at caller graph validation or GGML assert.
- **Tests**: Exercised via `test_zwaan_g3_m2_m3_forward.cpp`, `test_zwaan_z4_architectures.cpp` (CMake), `test_zwaan_z4_hybrid.cpp` (CMake).
- **Technical Debt**: Slight duplication with `zwaan_moe_split_*` inline MoE builders (`ggml_mul_mat_id` + weight-sum loops).
- **Cross-Platform Behavior**: Backend-agnostic GGML IR.

---

## Subsystem 7 — Tokenizer

### Module Card: `zwaan_tokenizer.{h,cpp}` (143L / 834L) & `zwaan_unicode_tables.h` (197L) `[RE-AUDIT AFTER Z8: #54 multi-family tokenizers]`
- **Purpose**: Pure C++17 BPE tokenizer, detokenizer, EOG checker, and chat-template renderer (zero libllama).
- **Inputs / Outputs**: GGUF vocab metadata -> `ZwaanTokenizer`; UTF-8 text <-> `int32_t[]` token IDs; `ChatMessage[]` -> prompt string.
- **Dependencies**: `zwaan_gguf_loader.h`, `zwaan_unicode_tables.h` (generated from Python `unicodedata 16.0.0`).
- **Invariants**: Supports `gpt2` byte-level BPE (`qwen2` default pre-tokenizer; `olmo/gpt2/mpt/jais/trillion/granite-docling` -> `pretokenize_gpt2`, `zwaan_tokenizer.cpp:409,676-681`) and `gemma4` raw UTF-8 SPM-style BPE (`:219-223,460-482`).
- **Memory Ownership**: Owned by `zwaan_model` (`zwaan_native_abi_internal.h:25`); immutable after load (thread-safe reads).
- **Runtime Cost**: O(N log N) BPE merges per call; allocates `std::string`/`std::vector` per encode/decode.
- **Failure Modes**: Unsupported tokenizer model returns load error -> `ZWAAN_STATUS_UNSUPPORTED` (`zwaan_native_abi_lifecycle.cpp:403-408`).
- **Tests**: `tests/cpp/test_zwaan_g3_m5_tokenizer.cpp` (not in CMake).
- **Technical Debt**: **Confirmed bug** — `apply_chat_template` (`zwaan_tokenizer.cpp:776-832`) validates only `tmpl_override`, NOT `chat_template_`; when `tmpl_override` is empty and `chat_template_` is ANY non-empty string (e.g. Llama-3/Gemma-4), it silently emits ChatML `<|im_start|>`. Also 834L (>800L threshold).
- **Cross-Platform Behavior**: Pure C++17 UTF-8; platform-independent.

---

## Subsystem 8 (C++ Side) — Memory Estimate & Admission

### Module Card: `zwaan_memory_estimate.cpp` (214L) `[RE-AUDIT AFTER Z8: #28/#96 >=48GB RAM gate]`
- **Purpose**: Pre-allocation VRAM/RAM estimator separating mmap-resident, anonymous repacked, KV, recurrent, QSA kpool, PLE, and workspace domains.
- **Inputs / Outputs**: `NativeWeightModel`, `n_ctx`, `n_seq_max`, KV dtypes, budgets -> `NativeMemoryEstimate` (`zwaan_moe_streamer.h:71-118`).
- **Dependencies**: `zwaan_residency`, `zwaan_weight_loader`, `zwaan_kv_cache`, `zwaan_recurrent_state`.
- **Invariants**: Uses `mincore()` for `exp_mmap_resident_bytes` (`zwaan_memory_estimate.cpp:2,107-115`), separates `CPU_REPACK` anon (`:96-106`), accounts hetero KV / recurrent / QSA kpool / PLE (`:153-212`). Overflow-safe saturating sums in `total_vram_required()` / `total_ram_required()`.
- **Memory Ownership**: Pure computation; returns POD struct.
- **Runtime Cost**: Startup/planning; `mincore()` scans CPU expert mmap ranges.
- **Failure Modes**: Zero/unknown host RAM returns conservative fallback (`mincore` unsupported on Win32).
- **Tests**: Exercised indirectly by `test_zwaan_z43_moe_qsa.cpp` (CMake) / `test_zwaan_resource_ownership.cpp` (not in CMake).
- **Technical Debt**: Duplicated budgeting math vs Rust `planner/` (`01a` Subsystem 8); `NativeMemoryEstimate` lives inside `zwaan_moe_streamer.h` rather than an admission header.
- **Cross-Platform Behavior**: `mincore()` on Linux/macOS; Win32 reports 0/fallback `[UNCHECKED exact fallback]`.

### Module Card: `zwaan_admission.h` (831L, header-only) `[RE-AUDIT AFTER Z8: #28/#96 pressure gates]`
- **Purpose**: Cross-platform host memory, swap, zram, cgroup v2, PSI, and GPU VRAM reserve admission logic.
- **Inputs / Outputs**: OS probes -> `ZwaanHostMemorySnapshot`, `ZwaanPressureLevel`, P3/budget admission verdicts (`zwaan_evaluate_p3_admission` `:572`, `zwaan_validate_resource_budget` `:756-831`).
- **Dependencies**: `zwaan_platform.h`, Linux `/proc`+`/sys` / Darwin sysctl / Win32 APIs.
- **Invariants**: Dynamic OS reserve = 6% RAM clamped `[256 MiB, 2 GiB]` (`zwaan_admission.h:127-142`); dynamic VRAM floor = 3.5% total clamped `[32, 512] MiB` (`:472-494`); UMA vs discrete split in `zwaan_validate_resource_budget` (`:756-831`).
- **Memory Ownership**: Header-only stack structs; zero persistent allocations.
- **Runtime Cost**: Startup + periodic runtime checks (every 16 decode steps in `zwaan_qwen2_eval.cpp:336-341`); Linux reads `/proc/meminfo`, `/proc/self/status`, `/proc/pressure/memory` (`:76,263-285,390`), `/proc/swaps` + zram `mm_stat` (`:323-376`), cgroup v2 ancestors (`:409-442`).
- **Failure Modes**: Elevated/critical PSI, cgroup exhaustion, zram thrash, or Win32 commit exhaustion reject allocation fail-closed.
- **Tests**: `tests/cpp/test_argus_admission.cpp` (legacy, not in CMake); runtime checks covered by `test_zwaan_expert_cache*.cpp` (CMake).
- **Technical Debt**: 831L header-only file (>800L); repeated `/proc` probing across `zwaan_admission.h`, `ExpertCache::init`, `PleStorageTable`, and Rust `telemetry/`.
- **Cross-Platform Behavior**: Linux (meminfo/PSI/zram/cgroup v2), Win32 commit limit (`:443-455`), Darwin `memorystatus_vm_pressure_level` (`:456-466`).

---

## Subsystem 9 — Memory Allocator

### Module Card: `zwaan_buffer_pool.{h,cpp}` (219L / 474L)
- **Purpose**: `ModelWeightStore` (`zwaan_buffer_pool.cpp:39-171`) for immutable weights and context-scoped `ZwaanBufferPool` (`:175-472`) for reusable backend scratch buffers with event-ordered recycling.
- **Inputs / Outputs**: Byte size + backend buffer type -> pooled slot handle; batch acquire/release.
- **Dependencies**: `ggml-backend`.
- **Invariants**: Best-fit reuse slack `<= max(2x, +64 KiB)` (`zwaan_buffer_pool.cpp:231`); per-slot `ggml_backend_event_t` wait/sync before reuse (`:193-198,247-256,406-424`); transactional `acquire_batch` rollback on partial failure (`:358-388`).
- **Memory Ownership**: Owns all pooled `ggml_backend_buffer_t` and events; released in destructor after sync.
- **Runtime Cost**: O(slots) best-fit scan; avoids cudaMalloc/free churn.
- **Failure Modes**: OOM during batch acquire rolls back previously acquired slots in that call.
- **Tests**: `tests/cpp/test_zwaan_resource_ownership.cpp` (not in CMake).
- **Technical Debt**: Linear scan over pool slots; separate from GGML's internal `ggml_gallocr_t` used by `MoESplit*`.
- **Cross-Platform Behavior**: Pure `ggml_backend_buffer_t` + `ggml_backend_event_t` abstraction.

### Module Card: `zwaan_paged_kv_alloc.cpp` (832L) `[RE-AUDIT AFTER Z9: #30 slab-row scatter vs block-table paged attn]`
- **Purpose**: Dual-tier (GPU/Host) fixed-block slab allocator for `PagedKvCache` supporting per-layer heterogeneous KV dtypes, pinned host slabs, and free-slot tracking.
- **Inputs / Outputs**: `PagedKvConfig` + seq/block requests -> allocated `BlockHandle{id, generation}` (ABA-safe).
- **Dependencies**: `zwaan_paged_kv.h`, `zwaan_kv_policy.h`, `ggml-backend`.
- **Invariants**: Slab rows grouped per physical block ID; generation counter prevents stale handle reuse; enforces `gpu_blocks`/`host_blocks` capacity and optional pinned host slab.
- **Memory Ownership**: Owns GPU & host slab `ggml_backend_buffer_t`s and block metadata arrays inside `PagedKvCache`.
- **Runtime Cost**: Allocation scans free-slot array linearly **O(N)** (`zwaan_paged_kv_alloc.cpp:754-768`).
- **Failure Modes**: Tier exhaustion returns OOM/false cleanly; partial alloc rolls back.
- **Tests**: `tests/cpp/test_zwaan_paged_kv.cpp` (not in CMake), `test_zwaan_z4_hetero_kv.cpp` (CMake), `test_zwaan_mixed_kv_dtype.cpp` (CMake).
- **Technical Debt**: 832L (>800L); O(N) free-slot scan should be free-list/bitmap; dense slab-row layout forces dense `KQ_mask` (`Z9 #30`).
- **Cross-Platform Behavior**: Uses `zwaan_backend_host_buffer_type` (returns `nullptr` on UMA, `zwaan_backend.h:554-559`).

---

## Subsystem 10 (C++ Side) — Tensor Placement

C++ tensor placement spans three layers (Rust planner owns policy; see `01a` Subsystem 10):
1. **Load-time placement** (`zwaan_weight_loader.cpp:456-622`): first `n_gpu_layers` non-expert blocks packed into GPU buffer chunks; remainder + routed experts on CPU mmap or `CPU_REPACK` (`zwaan_repack_loader.cpp`); PLE table deferred header-only (`zwaan_weight_loader.cpp:65-107`).
2. **Runtime residency domains** (`zwaan_residency.cpp`, detailed in Subsystem 24): classifies tensors into `FileBackedLazy`, `FileBackedStreaming`, `AnonRepacked`, `MutableRuntime`, `DeviceOffloaded`.
3. **Split-tier MoE placement** (`zwaan_expert_cache.cpp`, `zwaan_moe_split_{exec,hybrid}.cpp`, detailed in Subsystems 20–21): dynamically promotes selected raw GGUF expert slices into GPU SoA arena while leaving misses on CPU mmap/`CPU_REPACK`.
`[RE-AUDIT AFTER Z8: #28/#96 — G3 ABI rejects n_cpu_moe >= 0 and tensor_overrides > 0 at zwaan_native_abi_lifecycle.cpp:343-346; Windows beta.5 confirmation pending]`

---

## Subsystem 11 — Native Runtime

### Module Card: `zwaan_qwen2_runner.{h,cpp}` (702L / 345L)
- **Purpose**: Core runtime struct (`Qwen2Runner`) owning backends, scheduler, threadpool, KV/recurrent stores, split executors, expert cache, PLE table, and per-sequence samplers.
- **Inputs / Outputs**: `NativeWeightModel` + `Qwen2ContextConfig` -> runner execution API consumed by `zwaan_native_abi_*`.
- **Dependencies**: All S4–S21 modules.
- **Invariants**: Teardown order `detach_backends() -> free backends -> destroy()` (`zwaan_qwen2_runner.cpp:60-70`). `resolve_attention_dispatch` (`:254-343`) resolves FA vs Standard vs Auto.
- **Memory Ownership**: Single owner via `std::unique_ptr` inside `zwaan_context` (`zwaan_native_abi_internal.h:31`).
- **Runtime Cost**: Thin dispatch wrapper; zero per-token allocations in steady state.
- **Failure Modes**: Invalidated flag blocks further eval; `SingleThreadOwner` rejects concurrent entry.
- **Tests**: `tests/cpp/test_zwaan_native_z1.cpp`, `test_zwaan_g3_m6_generate.cpp` (both not in CMake).
- **Technical Debt**: **Contradiction**: `resolve_attention_dispatch` (`zwaan_qwen2_runner.cpp:263`) disables `enable_mixed_kv_dtype` when `cfg_.paged_kv` is true, whereas `zwaan_qwen2_create.cpp:134-145` enables it via `evaluate_paged_kv_capabilities`.
- **Cross-Platform Behavior**: Delegates OS specifics to `zwaan_backend*`, `zwaan_cpu_threadpool.h`, `zwaan_platform.h`.

### Module Card: `zwaan_qwen2_create.cpp` (879L) `[RE-AUDIT AFTER Z9: #30/#31]`
- **Purpose**: Constructs `Qwen2Runner`: computes no-RSS model identity digest, probes hardware/threadpool, allocates KV/recurrent/QSA stores, opens `PleStorageTable`, reserves `ggml_backend_sched`, measures `oo=1 - oo=0` workspace delta, initializes `ExpertCache` + split executor.
- **Inputs / Outputs**: `NativeWeightModel` + `Qwen2ContextConfig` -> `std::unique_ptr<Qwen2Runner>` + `ExecResult`.
- **Dependencies**: `zwaan_gguf_digest`, `zwaan_paged_kv_caps`, `zwaan_adaptive_exec`, `zwaan_expert_cache`, `zwaan_moe_split_*`, `zwaan_ple_storage`.
- **Invariants**: Never stores sampled fingerprint in `model_sha256`; binds `instance_scoped_id` on unverified/replaced shards (`zwaan_qwen2_create.cpp:153-170`); sizes QSA `kpool` to `max(n_ctx, kv_tier_row_capacity())` (`:105,:369-371`); sets GPU FA `effective_accum = Unknown` (`:230-232`); opens `ple_table_.open(...)` when deferred/forced (`:580-624`); dynamic runtime margin = `clamp(total_vram/40, 32 MiB, 128 MiB)` (`:775-777`).
- **Memory Ownership**: Transfers runner ownership to caller on `ExecStatus::Ok`; partial state freed via `unique_ptr` on error.
- **Runtime Cost**: Startup-heavy: extra `recreate_sched(true/false)` probe (`:781,794`) measures `oo=1` workspace delta when `OpOffloadMode::Auto` & non-QSA.
- **Failure Modes**: OOM, invalid args, `oo=0` restore failure (`:795`), expert cache init error (`:818`), split-exec decline cleanly destroys cache arena (`:837,850,853`).
- **Tests**: `tests/cpp/test_zwaan_z43_moe_qsa.cpp` (CMake), `test_zwaan_expert_cache_gpu.cpp` (CMake).
- **Technical Debt**: 879L (>800L); creates `recreate_sched` churn during `oo=1` delta probe.
- **Cross-Platform Behavior**: Calls `ggml_backend_dev_memory`; handles UMA via `zwaan_backend.h`.

### Module Card: `zwaan_qwen2_eval.cpp` (873L) & `zwaan_qwen2_eval_split.cpp` (537L)
- **Purpose**: Single-ubatch evaluation (`eval_ubatch`), transactional KV/recurrent planning, split-tier MoE decode/prefill dispatch, GPU argmax + lazy logits D2H, persistent threadpool binding.
- **Inputs / Outputs**: Tokens, positions, seq IDs, output indices -> updated KV/recurrent state + host logits or 8B GPU argmax+sum.
- **Dependencies**: `zwaan_qwen2_graph`, `zwaan_moe_split_exec`, `zwaan_moe_split_hybrid`, `zwaan_cpu_threadpool`, `zwaan_kv_cache`, `zwaan_paged_kv`, `zwaan_recurrent_state`.
- **Invariants**: `SingleThreadOwner::ScopedGuard` (`zwaan_qwen2_eval.cpp:95-98`); `PlanGuard` RAII (`:201-205`); `abort_active_plan` invalidates context if `abort_batch_write` fails (`:173-188`); overwrite abort invalidates context (`:744-750`); runtime VRAM reserve check every 16 decode steps (`:336-341`); delta-mask fast path for contiguous single-seq decode (`:645-649`). Split dispatch routes to `hybrid_split_exec_->run_token` (`zwaan_qwen2_eval_split.cpp:162`), `split_exec_->run_token` (`:309`), `split_exec_->run_prefill` (`:475`).
- **Memory Ownership**: Reuses `pinned_logits_`, `pinned_scalars_`, `cached_decode_gh_`; keeps `last_temp_gh_` alive when lazy GPU logits pointer pending (`zwaan_qwen2_eval.cpp:816-819`).
- **Runtime Cost**: Hot decode path; avoids full-vocab D2H when greedy (`last_logits_d2h_us = 0`, `:814`).
- **Failure Modes**: Mid-batch failure, cancel, OOM, or `ggml_backend_sched_compute` failure -> rollback or `invalidated_=true`.
- **Tests**: `tests/cpp/test_zwaan_batch_order_audit.cpp` (not in CMake), `test_zwaan_cuda_graph_stress.cpp` (CMake), `test_zwaan_prefill_opt.cpp` (CMake).
- **Technical Debt**: 873L (>800L); monolithic `eval_ubatch` mixes planning, VRAM guard, caching, execution, routing trace, and D2H.
- **Cross-Platform Behavior**: Uses `ggml_backend_*` async/sync and pinned host fallback vector.

### Module Card: `zwaan_qwen2_lifecycle_seq.cpp` (992L) `[RE-AUDIT AFTER Z8: #27 WATCHLIST-01 ceiling & Qwen4 pp=2080>2048]`
- **Purpose**: Sequence lifecycle (`create`/`destroy`/`reset`/`fork`/`seal`/`attach`/`migrate`), multi-ubatch `eval_batch`, hybrid grouping, rollback, and abort-callback teardown barrier.
- **Inputs / Outputs**: Multi-seq batch or lifecycle requests -> committed/rolled-back KV+recurrent state.
- **Dependencies**: `zwaan_qwen2_eval`, `zwaan_paged_kv_*`, `zwaan_recurrent_*`.
- **Invariants**: Atomic hybrid rollback/fork/seal/attach/migrate (`zwaan_qwen2_lifecycle_seq.cpp:188-539`); `abort_cb_` teardown spin-yield barrier (`:557-566`); `eval_batch` sets `skip_tx_backups=true` when `!single_ubatch_call` (`:771-783,880`) to avoid double checkpoint backup; post-prefill `Auto` mode restores `oo=0` scheduler when `!last_logits_tensor_` (`:980-987`).
- **Memory Ownership**: Allocates temporary `std::vector` gather/reorder buffers on multi-group `eval_batch` (`:817-907`).
- **Runtime Cost**: Chunked `n_ubatch` loop; `reclaim_swa_blocks(-1)` post-batch when SWA reclaim active (`:969-971`).
- **Failure Modes**: Overwrite failure with `offset > 0` marks context invalid (`:952-956`); rollback failure invalidates context (`:810-813`).
- **Tests**: `tests/cpp/test_zwaan_native_z1.cpp`, `test_zwaan_paged_kv.cpp` (not in CMake).
- **Technical Debt**: **992L — 8 lines from 1000L hard ceiling (`WATCHLIST-01`)**; urgent split into `lifecycle_seq_ops.cpp` + `eval_batch.cpp`.
- **Cross-Platform Behavior**: Pure C++17 + `std::this_thread::yield()`.

### Module Card: `zwaan_sampling.{h,cpp}` (114L / 420L)
- **Purpose**: Backend-independent token sampling over borrowed host logits: greedy, top-k, top-p, min-p, repeat/frequency/presence penalties, deterministic per-seq RNG.
- **Inputs / Outputs**: `float *` logits + `SamplingConfig` + `recent_tokens` -> `int32_t` token ID.
- **Dependencies**: C++17 stdlib only.
- **Invariants**: Supports `repeat_penalty`, `frequency_penalty`, `presence_penalty` (`zwaan_sampling.cpp:76-93,272-276`), `top_k`/`top_p`/`min_p` (`:17,70-73`); non-finite logit guard (`[UNCHECKED exact line]`).
- **Memory Ownership**: Per-sequence sampler state owned inside `Qwen2Runner::samplers_` (`zwaan_qwen2_create.cpp:857-860`).
- **Runtime Cost**: O(V) greedy/fast path; O(V) + partial sort on stochastic sampling.
- **Failure Modes**: Invalid `output_index`/null logits -> `ExecStatus::InvalidArgument`.
- **Tests**: `tests/cpp/test_zwaan_sampling.cpp` (not in CMake).
- **Technical Debt**: Duplicated sampling logic exists inside `llama_ref_exec.cpp:240-374` (which lacks frequency/presence penalties, `:386-388`).
- **Cross-Platform Behavior**: Pure C++17 `<random>` / `<cmath>`.

---

## Subsystem 12 — C ABI Boundaries

> **Full 47-row symbol table**: see `01-architecture-atlas.md` (not duplicated here). Exact verified census at `6c909ff7`:

| Boundary / Artifact | Declared | Defined | Missing vs `zwaan_engine.h` (47) | Status |
|---|---:|---:|---|---|
| `include/zwaan_engine.h` (635L) | 47 `ZWAAN_API` | — | — | Canonical public ABI v1 |
| `engine/src/zwaan_native_abi_{lifecycle,exec}.cpp` (648L/676L) | — | **47 / 47** | 0 | Primary runtime (`libzwaan_native_engine.so`) |
| `engine/src/llama_ref_{lifecycle,exec}.cpp` (851L/687L) | — | **41 / 47** | 6 paged/exec-stats (`context_create_paged`, `context_get_exec_stats`, `kv_get_paged_stats`, `kv_migrate_seq`, `paged_kv_default_params`, `seq_fork_prefix`) | Optional `-DZWAAN_BUILD_REFERENCE=ON` (`engine/CMakeLists.txt:13,257`) `[RE-AUDIT AFTER Z8: #43]` |
| `include/argus_engine.h` (498L) + `argus_abi_compat.cpp` (365L) | 35 `ARGUS_API` | **35 / 47** | 12 (the 6 above + `sample_next_ex`, `sampling_ex_default_params`, `seq_create`, `seq_destroy`, `seq_reset`, `seq_set_seed`) | Deprecated `-DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF` (`:14,206`) `[RE-AUDIT AFTER Z8: #43]` |
| `argus_cache/csrc/` (**24 files**, not 27) | — | — | Legacy libllama-coupled cache/P3/attention code (`ggml_layer_prefill.cpp` 898L, `argus_expert_stats.h` 780L, `argus_dynamic_ram.cpp` 726L, `ggml_cuda_external.cu` 698L, `ggml_decode_attention.cpp` 698L, `ggml_kv_tiers.cpp` 678L, `ggml_split_attention.cu` 654L) | Legacy G1/reference only; G5 retirement `[RE-AUDIT AFTER Z8: #43]` |

### Module Card: `zwaan_native_abi_{internal.h,lifecycle.cpp,exec.cpp}` (93L / 648L / 676L) `[RE-AUDIT AFTER Z8: #28/#96; Z9: #30/#31]`
- **Purpose**: C ABI v1 exception firewall, POD versioning validator, handle hierarchy (`zwaan_engine` -> `zwaan_model` -> `zwaan_context`), and thin adapter onto `NativeWeightModel`/`ZwaanTokenizer`/`Qwen2Runner`.
- **Inputs / Outputs**: Versioned POD structs (`struct_size`, `abi_version=1`) & opaque handles -> `zwaan_status_t` + `thread_local g_last_error`.
- **Dependencies**: `include/zwaan_engine.h`, `zwaan_backend.h`, `zwaan_qwen2_runner.h`, `zwaan_tokenizer.h`, `zwaan_weight_loader.h`.
- **Invariants**: `validate_pod_in` rejects wrong `abi_version` or `struct_size < sizeof(T)`, accepts `nullptr` (`zwaan_native_abi_internal.h:42-52`). `validate_pod_out` permits `0`-initialized `abi_version`/`struct_size` (`:54-69`). Every `extern "C"` entrypoint wraps `try / catch (std::exception) / catch (...)` (zero exceptions cross ABI).
- **Memory Ownership**: Opaque handles own `std::unique_ptr` payloads (`zwaan_native_abi_internal.h:15-34`); borrowed `zwaan_logits_view_t.data` valid only until next mutating call (`include/zwaan_engine.h:24-29`).
- **Runtime Cost**: Negligible dispatch; `zwaan_context_cancel` / `reset_cancel` are lock-free atomics.
- **Failure Modes**: **G3 ABI guards** reject `n_cpu_moe >= 0 || n_tensor_overrides > 0` (`zwaan_native_abi_lifecycle.cpp:343-346`), `ZWAAN_PREFILL_MODE_LAYER_MAJOR_P3` (`:500-503`), `adaptive_mtp` (`:504-507`), and `zwaan_context_create_paged` sets `cfg.g3_abi_boundary = true` (`:530`), causing `zwaan_paged_kv_caps.cpp:120` to reject MoE paged KV.
- **Tests**: `tests/cpp/test_zwaan_c99_abi.c` (CMake), `test_zwaan_engine_abi.cpp` (not in CMake).
- **Technical Debt**: (1) `zwaan_kv_migrate_seq` hardcodes `async_transfer = false` (`zwaan_native_abi_exec.cpp:488`, **`[ABI-APPROVAL-NEEDED #1]`**, `Z9 #30`); (2) `isolation_domain`, `seal_seq_prefix`, `attach_cached_prefix` absent from `zwaan_engine.h` (**`[ABI-APPROVAL-NEEDED #2]`**, `Z9 #30/#45`), plus persistent KV/hybrid serialization (**`[ABI-APPROVAL-NEEDED #3]`**, `Z9 #31`); (3) `zwaan_context_get_telemetry` hardcodes `kv_mirror_cells = 0`, `p3_ready = false` (`zwaan_native_abi_exec.cpp:382-384`); (4) `capability_flags` omits `P3_*`, `KV_HOST_MIRROR`, `ADAPTIVE_MTP`, `VOC_GATE` (`zwaan_native_abi_lifecycle.cpp:194-197`); (5) `zwaan_sample_next_ex` skips nested `base` check when `base.struct_size == 0` (`zwaan_native_abi_exec.cpp:339-341`); (6) `discover_devices` does not validate `out_devices[i]` POD headers (`zwaan_native_abi_lifecycle.cpp:285-316`).
- **Cross-Platform Behavior**: `ZWAAN_API` uses `__declspec(dllexport/dllimport)` on Win32, `visibility("default")` on POSIX (`include/zwaan_engine.h:67-75`).

### Module Card: `llama_ref_{internal.h,lifecycle.cpp,exec.cpp}` & `argus_abi_compat.cpp` (186L / 851L / 687L / 365L) `[RE-AUDIT AFTER Z8: #43 G5 retirement]`
- **Purpose**: Transitional libllama-backed oracle adapter (`llama_ref_*`, `implementation_name="llama_ref_engine"`) and `argus_*`->`zwaan_*` `reinterpret_cast` forwarding shim.
- **Inputs / Outputs**: Identical ABI v1 structs; `llama_ref_*` swaps thread-local `ArgusConfig`/`pci_bus_id` via `ContextThreadScope` (`llama_ref_internal.h:113-125`).
- **Dependencies**: `llama`, `ggml-backend`, `argus_cache/csrc/` headers.
- **Invariants**: 64-bit handle magics (`kMagicEngine`/`kMagicModel`/`kMagicContext`, `llama_ref_internal.h:78-80`); `argus_abi_compat.cpp:12-29` `static_assert`s struct sizes and offsets.
- **Memory Ownership**: Ref-counted `llama_backend_init/free` (`llama_ref_lifecycle.cpp:286-290,317-319`); tracks `active_models`/`active_contexts` with stderr warnings on out-of-order free.
- **Runtime Cost**: Extra `llama_batch_ext` staging; `zwaan_seq_*` return `UNSUPPORTED` (`llama_ref_exec.cpp:403-425`).
- **Failure Modes**: `argus_status_name` returns `"OK"` without `ARGUS_STATUS_` prefix (`argus_abi_compat.cpp:65-80`), diverging from `zwaan_status_name` (`"ZWAAN_STATUS_OK"`). `llama_ref_exec.cpp:617-672` uses marker-based Jinja chat-template fallback.
- **Tests**: Legacy `test_argus_*.cpp` (not in CMake); `test_zwaan_loader_diff.cpp` (not in CMake).
- **Technical Debt**: Scheduled for G5 retirement once native covers oracle parity (`Z8 #43`); `llama_ref_lifecycle.cpp` 851L.
- **Cross-Platform Behavior**: Depends on libllama/argus_cache build flags (`ZWAAN_BUILD_REFERENCE`).

---

## Subsystem 13 — GGML Backend

### Module Card: `engine/CMakeLists.txt` (324L), `ggml_substrate/` (28L + 8L), `zwaan_backend.h` (559L), `zwaan_backend_loader.h` (398L), `zwaan_platform.h` (863L) `[RE-AUDIT AFTER Z8: #28 Windows beta.5]`
- **Purpose**: Build graph, dynamic backend plugin loader, device classification/deduplication, PCI pinning, and OS platform abstraction.
- **Inputs / Outputs**: Env vars (`ZWAAN_DEVICE_BACKEND`, `ZWAAN_DEVICE_PCI_BUS_ID`, `ZWAAN_DISABLE_METAL`) -> loaded `ggml_backend_dev_t`s + `ZwaanBackendCaps`.
- **Dependencies**: `ggml`, `ggml-base`, OS dynamic linker (`dlopen` / `LoadLibraryExW`).
- **Invariants**: Targets: `zwaan_native_core` (6 cpp -> `ggml-base`), `zwaan_native_runtime` (37 cpp -> `core ggml ggml-base`), `zwaan_native_engine` (2 ABI cpp, `-fvisibility=hidden`, `-Wl,--allow-shlib-undefined` on Linux `engine/CMakeLists.txt:198`, `WINDOWS_EXPORT_ALL_SYMBOLS` gated `:161`). Plugin allowlist `zwaan_ggml_backend_plugin_key` matches GGML `1579b02` (`zwaan_backend.h:263-325`). `zwaan_backend_host_buffer_type` returns `nullptr` for UMA (`:554-559`). Split CUDA wheel RPATH `$ORIGIN:$ORIGIN/../../zwaan/_lib` (`engine/cmake/ggml_substrate/CMakeLists.txt:19-21`).
- **Memory Ownership**: **Process-lifetime leak by design** — `s_loaded_mods` / `s_dll_dir_cookies` in `zwaan_backend_loader.h:158-163,294-396` are never unloaded.
- **Runtime Cost**: One-time backend load guarded by `g_init_mu` + `g_engine_refcount == 0` (`zwaan_native_abi_lifecycle.cpp:181-189`).
- **Failure Modes**: Explicit GPU backend request missing -> `ZWAAN_STATUS_UNSUPPORTED` (refuses silent CPU fallback, `zwaan_native_abi_lifecycle.cpp:367-372`). Windows rejects CUDA 13.x DLL dir discovery (CUDA 12.x only, `zwaan_backend_loader.h:81-256`).
- **Tests**: `tests/cpp/test_zwaan_hardware_discovery.cpp`, `test_posix_platform.cpp`, `test_win32_platform.cpp` (all not in CMake).
- **Technical Debt**: `zwaan_platform.h` 863L (>800L; internal helpers `[UNCHECKED]` line-by-line post-compaction); zero backend unload path; plugin allowlist pinned to GGML `1579b02`.
- **Cross-Platform Behavior**: `macos.cmake:3-8` isolates `@rpath`/`@loader_path` so CUDA cache keys don't churn; macOS honors `ZWAAN_DISABLE_METAL=1` (`zwaan_backend_loader.h:297-335`); Windows uses Unicode `LoadLibraryExW` (`:142`).

---

## Subsystem 14 — CUDA Execution `[RE-AUDIT AFTER Z9: #44 multi-GPU/speculative]`

Zwaan contains **zero raw `.cu` kernels** inside `engine/src/` (legacy `argus_cache/csrc/*.cu` is reference-only). All GPU execution goes through GGML's backend API (`ggml-cuda` dynamically loaded at runtime):
- **Device selection & dedup**: `zwaan_backend.h:61-86` (PCI normalization), `:346-362` (UMA check), `:418-496` (PCI dedup + capability rank), `:506-514` (thread-local `ZwaanDeviceScope`).
- **Streams & events**: `ggml_backend_dev_init(gpu_dev, nullptr)` creates dedicated async H2D transfer streams in `ExpertCache::init` (`zwaan_expert_cache.cpp:587-593`) and `NativeMoEStreamer::init` (`zwaan_moe_streamer.cpp:151-159`), ordered against compute via `ggml_backend_event_record/wait/synchronize`.
- **CUDA Graph compatibility**: `zwaan_qwen2_graph.cpp:152-177,214-228` uses a 256-slot × 64B-stride LRU bucket offset to prevent `ggml-cuda` `cudaGraphExecUpdate` collisions (Z10-A `#34`). `MoESplitDecodeExecutor` uses per-hit-count (`1..k`) static `io_hit_pkt_[h]` packets so `hit_experts` graphs stay shape-invariant (`zwaan_moe_split_exec.h:263-268`), cutting Gemma-4-26B `cudaGraphLaunch` from 121 -> 61/tok (`:309`).
- **Offload boundaries & `gpu_argmax`**: non-expert weights + KV + optional ExpertCache arena live on GPU; routed expert misses stay on CPU mmap/`CPU_REPACK` (`zwaan_moe_split_exec.cpp:624-721`). Greedy decode uses on-device `ggml_argmax` + `ggml_sum_rows` finite guard (`zwaan_qwen2_graph.cpp:755-765`, `zwaan_moe_split_graphs.cpp:397-400`), returning 8B instead of full-vocab logits.
- **Pinned host staging**: `zwaan_backend_host_buffer_type(gpu_dev)` allocates pinned staging for `ExpertCache` (~3.19 MiB on Gemma-4-26B, `zwaan_expert_cache.cpp:562-576`), `MoESplit*` IO packets (`zwaan_moe_split_exec.cpp:407-412`, `zwaan_moe_split_hybrid.cpp:350-354`), and `pinned_logits_`/`pinned_scalars_`; falls back to pageable `std::vector` if null/UMA.
- **Known `ggml-cuda` workarounds**: (1) `zwaan_moe_split_prefill.cpp:4-5` compacts partial hits to eliminate `-1` IDs because `mmvq.cu` casts negative IDs to `uint32_t`; (2) `zwaan_moe_split_hybrid.cpp:259-261,741-758` dequantizes PLE rows on CPU because `ggml-cuda GGML_OP_CPY` lacks `IQ4_NL/Q5_K -> F32`.
- **Tests**: `tests/cpp/test_zwaan_cuda_graph_stress.cpp`, `test_zwaan_expert_cache_gpu.cpp`, `test_zwaan_expert_cache_hardening_gpu.cpp` (all CMake).

---

## Subsystem 15 — CPU Kernels & ISA

### Module Card: `zwaan_cpu_isa.{h,cpp}` (70L / 490L) & `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (611L) `[RE-AUDIT AFTER Z8: #28/#37]`
- **Purpose**: Runtime CPU ISA feature detection with guarded execution probes (preventing illegal-instruction crashes under virtualized/masked OS flags) and repack eligibility gating.
- **Inputs / Outputs**: Hardware probes -> `CpuIsaCaps` (`avx2`, `avx512f`, `neon`, etc., `exec_verified` flag, `supports_cpu_repack()`).
- **Dependencies**: POSIX `sigsetjmp`/`siglongjmp` (`zwaan_cpu_isa.cpp:60,439,465`), MSVC SEH `__try`/`__except` (`:443-451`), OS CPUID/XCR0/auxval/sysctl/`IsProcessorFeaturePresent`.
- **Invariants**: `supports_cpu_repack() = avx2 || avx512f || neon` (`zwaan_cpu_isa.h:52-54`). Signal probe disabled under TSan (`zwaan_cpu_isa.cpp:39-51,438-440`).
- **Memory Ownership**: Stateless value return / cached static struct.
- **Runtime Cost**: One-time startup probe.
- **Failure Modes**: Windows/TSan set `exec_verified = false` (`zwaan_cpu_isa.cpp:254,278,284,385`), relying on OS-reported flags only.
- **Tests**: `tests/cpp/test_zwaan_cpu_isa.cpp` (CMake).
- **Technical Debt**: `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (611L, MrDiyaRoy MIT PR #33386, LUT-free `Q4_0_8x8` x86 GEMM/GEMV w/ XOR fix) is applied to CPU plugins by `scripts/build_backend.sh:162` and all 6 CPU CI/release workflows (`ci.yml:225,401`, `macos-ci.yml:173,584`, `publish-pypi.yml:114`, `release-macos.yml:174`, `release-windows.yml:112,281`, `windows-ci.yml:99`); CUDA substrate cache & local Z6–Z7 benchmark builds remain unpatched `1579b02`.
- **Cross-Platform Behavior**: Full POSIX SIGILL probe; Win32 SEH helper present but probe marks `exec_verified=false`; ARM64 NEON + x86 AVX2/AVX-512 paths.

---

## Subsystem 16 — Thread Pool

### Module Card: `zwaan_cpu_threadpool.h` (329L, header-only) `[RE-AUDIT AFTER Z8: #28 Windows <64 CPU group]`
- **Purpose**: Zero-patch dynamic GGML CPU threadpool wrapper creating a persistent worker pool bound across `eval_*` calls with adaptive polling and hybrid P-core affinity.
- **Inputs / Outputs**: `n_threads`, `poll`, optional cpumask -> persistent `ggml_threadpool_t` bound to `cpu_backend`.
- **Dependencies**: Dynamic `ggml_backend_reg_get_proc_address` resolution (`zwaan_cpu_threadpool.h:105-120`).
- **Invariants**: `GGML_SCHED_PRIO_NORMAL`, `paused=true`, `strict_cpu=false` (`:53`); `ZWAAN_CPU_TP_POLL` default `poll=5`, drops to `0` when `eff_n >= logical_cores` (`:31,55-57`). Strict teardown: `detach_backends() -> free backends -> destroy()` (`zwaan_qwen2_runner.cpp:60-70`).
- **Memory Ownership**: Owned by `Qwen2Runner`; detached before backend free to prevent dangling backend pointers.
- **Runtime Cost**: Eliminates per-eval worker spawn/teardown; `zwaan_adaptive_exec.h:386-434` selects `physical_cores` (decode) / `logical_cores` (batch) with 85C/92C thermal caps.
- **Failure Modes**: Missing proc address degrades cleanly to default GGML CPU backend threading.
- **Tests**: `tests/cpp/test_zwaan_cpu_threadpool.cpp` (CMake).
- **Technical Debt**: Win32 `SetThreadAffinityMask` cpumask capped `<64` logical CPUs (`zwaan_cpu_threadpool.h:60-72`); no multi-group (`>64` core) NUMA affinity yet.
- **Cross-Platform Behavior**: Linux/POSIX cpumask, Win32 Group 0 `<64` mask, macOS affinity no-op `[UNCHECKED exact macOS branch]`.

---

## Subsystem 17 — Graph Construction

### Module Card: `zwaan_qwen2_graph.cpp` (815L) `[RE-AUDIT AFTER Z9: #30 dense KQ_mask]`
- **Purpose**: Monolithic batch/decode GGML computation graph builder covering dense, MoE, Gemma4 dual dense+routed MoE, PLE/n-gram PLE, hybrid GDN/QSA, GPU argmax, and routing trace output marking.
- **Inputs / Outputs**: `n_tokens`, `n_kv`, `out_ids`, KV/recurrent tensors -> `GraphHandles{gctx, gf, logits, argmax, logits_sum}`.
- **Dependencies**: `zwaan_arch_ops`, `zwaan_hybrid_ops`, `zwaan_qsa_ops`, `zwaan_kv_cache`/`zwaan_paged_kv`, `zwaan_recurrent_state`.
- **Invariants**: 256-slot × 64B-stride LRU bucket offset mitigates `ggml-cuda` `cudaGraphExecUpdate` collisions (`zwaan_qwen2_graph.cpp:152-177,214-228`); dense `[n_kv, n_tokens]` `KQ_mask` (`:274-290`, confirms `Z9 #30` slab-span waste); Gemma4 PLE (`:343-374`), Qwen4 n-gram PLE (`:379-399`), Gemma4 dual dense+routed MoE (`:654-673`); routing trace marks `ffn_moe_topk-*` as outputs (`:770-784`, zero `eval_callback`).
- **Memory Ownership**: Caller frees `gctx` or caches it in decode cache (`cached_decode_gh_` / `last_temp_gh_`).
- **Runtime Cost**: Cached for matching decode shapes; rebuilt on shape/KV-pad changes.
- **Failure Modes**: Graph reserve failure -> `ExecStatus::OutOfMemory`.
- **Tests**: `tests/cpp/test_zwaan_g3_m2_m3_forward.cpp` (not in CMake), `test_zwaan_cuda_graph_stress.cpp` (CMake).
- **Technical Debt**: 815L (>800L); dense `KQ_mask` scales O(slab_span × n_tokens).
- **Cross-Platform Behavior**: Backend-agnostic GGML IR; LRU bucket primarily targets CUDA graph cache.

### Module Card: `zwaan_qwen2_layer_major.cpp` (629L) `[RE-AUDIT AFTER Z8: #28/#96 P3 layer-major & Gemma4 PLE gap]`
- **Purpose**: Layer-major prefill executor using `NativeMoEStreamer` to overlap layer-`il+1` expert H2D DMA with layer-`il` compute.
- **Inputs / Outputs**: Ubatch tokens/positions/masks -> updated KV cache + final logits.
- **Dependencies**: `zwaan_moe_streamer`, `zwaan_arch_ops`, `zwaan_kv_cache`/`zwaan_paged_kv`.
- **Invariants**: Calls `sched_reset` / `alloc_graph` / `synchronize` per layer (`zwaan_qwen2_layer_major.cpp:523-594`); allocates `layer_meta` vector per call (`:221`).
- **Memory Ownership**: Temporary per-layer `ggml_context` freed after sync.
- **Runtime Cost**: High host scheduling overhead (per-layer reset/sync) and calls `pkv_.seq_block_slots` inside per-token loops (`:90-98,138-149`).
- **Failure Modes**: Streamer transfer failure or cancel -> error/abort (rolled back at runner layer).
- **Tests**: `tests/cpp/test_zwaan_z43_moe_qsa.cpp` (CMake), `bench_zwaan_z43.cpp` (not in CMake).
- **Technical Debt**: **Doc/code gap**: comment at `:156` claims `(+ optional Gemma4 PLE / Qwen4 n-gram PLE)` but `:174-196` implements `ple_ngram` only (not Gemma4 `ple_dim > 0`).
- **Cross-Platform Behavior**: Relies on `NativeMoEStreamer` async stream (falls back to sync on non-async backends).

### Module Card: `zwaan_moe_split_{graphs.cpp (479L), hybrid_graphs.cpp (554L), prefill.cpp (874L)}`
- **Purpose**: Pre-built fused subgraph builders (`pre_0_`, `post_pre_[il][pmode]`, `branch_[il][h]`, `hit_experts_[h]`, `cpu_miss_[il][m]`, `post_lm_[pmode]`) for split-tier decode, plus split-tier prefill (`run_prefill`).
- **Inputs / Outputs**: Persistent IO tensors + ExpertCache arena -> allocated static & `n_kv`-dependent `ggml_cgraph` sets (or per-call prefill graphs).
- **Dependencies**: `zwaan_arch_ops`, `zwaan_hybrid_ops`, `zwaan_qsa_ops`, `zwaan_expert_cache`.
- **Invariants**: `MoESplitDecodeExecutor::emit_io_output` direct-binds contiguous op outputs into `io_buf_` to drop D2D `ggml_cpy` (`zwaan_moe_split_graphs.cpp:13-36`); `reserve_and_bind_group` probes max graph size and enforces fixed `gallocr` buffer size (`:38-72`, hybrid `:56-89`). `run_prefill` has all-hit fast path + `n_tokens <= 256` compacted partial-hit path (`zwaan_moe_split_prefill.cpp:335-339,567-627,629-809`).
- **Memory Ownership**: `pre_moe_galloc_`, `static_gpu_galloc_`, `cpu_galloc_` isolate dynamic `n_kv` from static shapes; `PpBuffers` RAII struct owns per-prefill IO (`zwaan_moe_split_prefill.cpp:50-75`).
- **Runtime Cost**: `rebuild_nkv_graphs` rebuilds ALL `3*(n_layers-1)+1` pre-MoE graphs on every `n_kv`/QSA-plan change (`zwaan_moe_split_exec.cpp:524`, `zwaan_moe_split_hybrid.cpp:654-656`); `run_prefill` allocates/frees `ggml_context`, `ggml_backend_buffer_t`, and `std::vector` per layer (`zwaan_moe_split_prefill.cpp:579-585,680-688,728-744,819-825`).
- **Failure Modes**: Gallocr invariant violation or OOM -> clean fallback to monolithic `eval_ubatch` when `!kv_mutated && !aborted`.
- **Tests**: `tests/cpp/test_zwaan_expert_cache_gpu.cpp`, `test_zwaan_expert_cache_hardening_gpu.cpp` (CMake).
- **Technical Debt**: `zwaan_moe_split_prefill.cpp` 874L (>800L); `zwaan_moe_split_hybrid_graphs.cpp:48-54` `emit_io_copy` always emits `ggml_cpy` (no direct-bind optimization), and `:215-224`+`:462-464` both marks `logits/argmax/sum` outputs and copies them.
- **Cross-Platform Behavior**: Pure GGML compute graphs; CUDA `mmvq.cu` negative-ID hazard avoided by compaction (`zwaan_moe_split_prefill.cpp:4-5`).

---

## Subsystem 18 — Attention

### Module Card: `zwaan_kv_policy.h` (185L), `zwaan_hybrid_ops.{h,cpp}` (111L / 448L), `zwaan_qsa_ops.{h,cpp}` (119L / 453L) `[RE-AUDIT AFTER Z9: #30 non-FA drift; Z8: #37 Q4_0 drift]`
- **Purpose**: Attention precision/dispatch guardrails, Flash Attention vs Standard fallback, wide-head promotion, Qwen gated attention / Gated DeltaNet / HyperConn / PLE n-gram conv, and QSA Lightning Indexer sparse masking.
- **Inputs / Outputs**: `Q/K/V` + KV cache views + `KQ_mask` (or `QsaGraphInputs`) -> attention output tensor.
- **Dependencies**: `zwaan_arch_ops`, `zwaan_backend.h` (`zwaan_resolve_attention_policy` `:103-126`), `ggml`.
- **Invariants**: `kGpuFaQuantMaxHeadDim = 256` (`zwaan_kv_policy.h:21`) promotes BOTH K and V to F16 on GPU FA when `hd > 256` (Gemma 4 `hd=512` cliff workaround, `:47-64`). `ggml_prec_set_acc(..., GGML_PREC_F32)` set on FA and KQ matmul (`zwaan_moe_split_graphs.cpp:187,192`). QSA pipeline: mean pool -> RMSNorm -> IMRoPE -> `ggml_lightning_indexer` (or plain-op fallback, `zwaan_qsa_ops.cpp:344-362`) -> `ggml_top_k` -> `ggml_top_k_mask` (or scatter fallback `:372-412`).
- **Memory Ownership**: Graph nodes inside caller's `ggml_context`; QSA `kpool` slab owned by `RecurrentStateStore`.
- **Runtime Cost**: Standard attn materializes `[n_kv, n_head]` KQ + transposed V (`zwaan_moe_split_exec.cpp:160-165`); FA avoids full score materialization. Dense `KQ_mask` wastes bandwidth on paged KV slab holes (`Z9 #30`).
- **Failure Modes**: `Z9 #30` notes non-FA masked-hole drift (`max_abs=0.4457`, from `z77-to-z9-issues.json`) and `Z8 #37` tracks Q4_0 KV drift; wide-head quantized FA avoids crash/corruption by promoting to F16.
- **Tests**: `tests/cpp/test_zwaan_mixed_kv_dtype.cpp`, `test_zwaan_swa_ring.cpp`, `test_zwaan_z43_moe_qsa.cpp` (all CMake).
- **Technical Debt**: Split-exec duplicates pre-MoE attention builders across `zwaan_moe_split_graphs.cpp` and `zwaan_moe_split_prefill.cpp` instead of calling shared `zwaan_arch_ops`.
- **Cross-Platform Behavior**: Backend-agnostic FA/standard dispatch; `ggml_lightning_indexer` / `ggml_top_k_mask` fall back gracefully to plain GGML ops when unsupported.

---

## Subsystem 19 — KV Cache & Recurrent State

### Module Card: `zwaan_kv_cache.{h,cpp}` (263L / 892L) `[RE-AUDIT AFTER Z8: #32 packed KV]`
- **Purpose**: Contiguous non-transposed KV cache (`v_trans=false`) with pad quantum `256`, single-sequence SWA circular ring buffer, and optional Sylvester Hadamard KV rotation.
- **Inputs / Outputs**: `KvBatchPlan` (prepare/commit/abort), rollback ranges, layer read views -> GPU/host `ggml_tensor *` K/V slabs.
- **Dependencies**: `zwaan_kv_policy.h`, `zwaan_state_compat.h`, `ggml-backend`.
- **Invariants**: `kPadQuantum = 256` (`zwaan_kv_cache.cpp:16`); SWA ring active for single-seq (`:113-185`); Sylvester Hadamard rotation (`:199-259,353-374`).
- **Memory Ownership**: Owns contiguous per-layer K/V tensors + rotation matrices inside `ggml_backend_buffer_t`.
- **Runtime Cost**: O(1) slot append via `ggml_set_rows`; zero fragmentation for single-seq, slab waste on sparse multi-seq holes.
- **Failure Modes**: Overflow returns `ExecStatus::ContextOverflow`; unrecoverable abort triggers context invalidation.
- **Tests**: `tests/cpp/test_zwaan_swa_ring.cpp`, `test_zwaan_z4_hetero_kv.cpp` (CMake).
- **Technical Debt**: 892L (>800L); dual contiguous vs paged KV codepaths across runner/graph/split-exec.
- **Cross-Platform Behavior**: GPU or CPU backend buffer via `kv_offload`.

### Module Card: `zwaan_paged_kv_{caps,compact,migrate,seq,share}.cpp` (144L / 186L / 781L / 689L / 664L) & `zwaan_paged_kv.h` (485L) `[RE-AUDIT AFTER Z9: #30/#31/#45]`
- **Purpose**: Heterogeneous dual-tier (GPU/Host) paged KV engine providing ABA-safe `BlockHandle{id, generation}`, 14-field `PrefixIdentity`, COW fork, sealed prefix cache (LRU unref), pure-SWA block reclaim, tier compaction, and seq tier migration.
- **Inputs / Outputs**: `PagedKvConfig`, `PagedKvCaps` check, seq lifecycle/fork/seal/attach/migrate calls -> block tables, stats, read views.
- **Dependencies**: `zwaan_paged_kv_alloc.cpp` (S9), `zwaan_kv_policy.h`, `zwaan_state_compat.h`, `ggml-backend`.
- **Invariants**: `exec_pins` guard live reads; `can_seal_seq_prefix_locked` (`zwaan_paged_kv_share.cpp:241-290`); `reclaim_swa_blocks` (`zwaan_paged_kv_compact.cpp:31-89`) & `compact_tier` (`:96-184`). `zwaan_paged_kv_caps.cpp:120` blocks MoE when `g3_abi_boundary == true`.
- **Memory Ownership**: Owns block tables, LRU prefix index, COW refcounts, and GPU/Host slab buffers inside `PagedKvCache` mutex `mu_`.
- **Runtime Cost**: Block-wise copies on COW/migration; slab-row scatter exposes sparse holes to dense `KQ_mask` (`Z9 #30`).
- **Failure Modes**: **Verified bugs/races**: (1) `zwaan_paged_kv_share.cpp:95-96,491-492` stores uniform `cfg_.type_k/v` (not per-layer dtypes) in `PrefixIdentity` (relies on `compat_digest` for mixed dtypes), while `matches_non_domain` (`:369-382`) omits `compat_digest`; (2) `fork_seq_prefix` error rollback (`:428-438`) decrements `ref_count` but leaves earlier blocks `SharedImmutable` + indexed; (3) `zwaan_paged_kv_migrate.cpp:165` (and `:303-312` `[UNCHECKED]` exact second read) reads `allocated_` before acquiring `mu_`; (4) `migrate_seq(..., async_transfer=true)` (`zwaan_paged_kv_migrate.cpp:189-203`) skips `local_pins` and partial-failure rollback.
- **Tests**: `tests/cpp/test_zwaan_paged_kv.cpp`, `test_zwaan_z2_boundary.cpp`, `test_zwaan_z2_integration.cpp` (not in CMake); `test_zwaan_mixed_kv_dtype.cpp` (CMake).
- **Technical Debt**: Missing persistent serialization (`Z9 #31`) and ABI exposure for `isolation_domain`/`seal_seq_prefix`/`attach_cached_prefix` (`Z9 #30/#45`).
- **Cross-Platform Behavior**: Host tier pinned buffer skipped on UMA.

### Module Card: `zwaan_recurrent_{state.h (303L), state.cpp (807L), checkpoint.cpp (477L)}` & `zwaan_state_compat.h` (219L) `[RE-AUDIT AFTER Z8: #27/#32]`
- **Purpose**: Manages Gated DeltaNet conv/SSM recurrent states, PLE conv states, QSA `kpool` slabs, FNV-1a checksummed snapshots, and transactional pre-eval backup/restore.
- **Inputs / Outputs**: `RecurrentStateSchema` + seq/slot IDs -> GPU/Host tensors, snapshots, `RecurrentStatus`.
- **Dependencies**: `zwaan_state_compat.h` (schema compatibility descriptor), `ggml-backend`.
- **Invariants**: Optional GPU D2D shadow backup gated by `ZWAAN_RECR_D2D_BACKUP` (`zwaan_recurrent_state.cpp:46`, fallback no-shadow); FNV-1a checksums detect corruption on restore.
- **Memory Ownership**: Owns recurrent state slabs, optional D2D shadow buffer, and bounded host checkpoint pool.
- **Runtime Cost**: O(state_bytes) per snapshot/restore; checkpoint pool bounded by `recurrent_max_checkpoint_bytes`.
- **Failure Modes**: Snapshot corruption/schema mismatch -> `RecurrentStatus` error -> runner invalidates context.
- **Tests**: `tests/cpp/test_zwaan_z4_hybrid.cpp` (CMake).
- **Technical Debt**: `zwaan_recurrent_state.cpp` 807L (>800L); redundant `!out_has_shadow` check (`zwaan_recurrent_state.cpp:135,297-299`); `migrate_all_tier` copies even inactive slots (`zwaan_recurrent_checkpoint.cpp:322-349`) and omits `d2d_backup_env_enabled()` on retry (`:370-372`); **`corrupt_seq_byte_for_test` compiled in production** (`:445-459`).
- **Cross-Platform Behavior**: Pure `ggml_backend_*` buffer/copy ops.

---

## Subsystem 20 — MoE Routing & Streaming

### Module Card: `zwaan_moe_split_{exec.h (323L), exec.cpp (788L), hybrid.h (354L), hybrid.cpp (900L)}` `[RE-AUDIT AFTER Z8: #28/#96; Z9: #45]`
- **Purpose**: Single-token split-tier MoE decode executors overlapping GPU-resident hit experts (+ shared FFN / Gemma4 dense FFN) with CPU-resident miss experts; hybrid variant adds GDN + QSA + HyperConn + async Layer-1 PLE overlap.
- **Inputs / Outputs**: Token embedding, pos, KV/recurrent slots, masks, `QsaKpoolPlan`, `ExpertCache`, optional `PleStorageTable` -> 8B argmax+sum or host logits.
- **Dependencies**: `zwaan_expert_cache`, `zwaan_moe_split_{graphs,hybrid_graphs}`, `zwaan_ple_storage`, `zwaan_routing_trace.h`, `SingleThreadOwner`.
- **Invariants**: `SingleThreadOwner` + `ExpertCache::ScopedDecodeOwner` guard entry (`zwaan_moe_split_exec.cpp:484-497`, `zwaan_moe_split_hybrid.cpp:572-576,626-631`). Refcounts acquired before GPU branch launch (`exec.cpp:628`, `hybrid.cpp:798`) and released right after with `gpu_work_submitted=true` (`exec.cpp:712`, `hybrid.cpp:846`). Hybrid validates capabilities dynamically via `validate_hybrid_split_plan_caps` (`hybrid.cpp:43-136`).
- **Memory Ownership**: Owns persistent GPU `io_buf_`, pinned host staging (`pin_buf_` / `pin_fallback_`), CPU IO buffers, three isolated `ggml_gallocr_t`s, and subgraph contexts.
- **Runtime Cost**: Hot decode path; coalesced single D2H packet `[moe_in|topk|weights]` and per-`h` H2D packet `[hit_slots|hit_weights]`. Hybrid prefetches Layer-1 PLE before `blk.0` (`hybrid.cpp:589-598`) and drains before `post_pre_[0]` (`:857-862`).
- **Failure Modes**: Pre-mutation failure sets `fallback_monolithic = !kv_mutated && !aborted` (`exec.cpp:552`, `hybrid.cpp:683`); post-mutation failure syncs GPU and surfaces error.
- **Tests**: `tests/cpp/test_zwaan_expert_cache_gpu.cpp`, `test_zwaan_expert_cache_hardening_gpu.cpp` (CMake).
- **Technical Debt**: `zwaan_moe_split_hybrid.cpp` 900L (at refactor ceiling); `ple_rows_hit`/`ple_rows_miss` timers in `HybridSplitDecodeTimers` never updated; hybrid lacks `RoutingRingBuffer *` param (present in `exec.cpp:640-650`); `has_failed_arena_gen_` checked in `hybrid.cpp:479` (`reacquire_buffers`) but not at entry of `run_token` (unlike `exec.cpp:500-504`).
- **Cross-Platform Behavior**: Backend-agnostic GGML streams/events; CPU dequant for PLE F32 upload (`hybrid.cpp:741-758`).

### Module Card: `zwaan_moe_streamer.{h,cpp}` (281L / 857L), `zwaan_moe_streaming.h` (111L), `zwaan_routing_trace.h` (166L) `[RE-AUDIT AFTER Z8: #28/#96 P3 layer-major]`
- **Purpose**: Layer-major whole-layer MoE weight streamer (`NativeMoEStreamer`) with double-buffered VRAM ring, async transfer stream + event WAR/WAW guards, and lock-free fixed-capacity `ARGETRC v1` routing ring (`RoutingRingBuffer`, 140B entry / 128B header, `zwaan_routing_trace.h:53-54`).
- **Inputs / Outputs**: `MoEStreamLayerPlan[]` + `MoEStreamConfig` -> staged GPU expert tensors; `RoutingRingEntry` -> `ARGETRC v1` binary trace.
- **Dependencies**: `zwaan_admission.h`, `zwaan_repack_loader.h`, `ggml-backend`.
- **Invariants**: `NativeMoEStreamer::plan_layers` checks overflow, VRAM reserve, and swap pressure (`zwaan_moe_streamer.cpp:207-335`); per-slot `host_stage_buf` eliminates async DMA WAR races (`zwaan_moe_streamer.h:217`). `DisabledMoEStreamer` provides fail-closed stub (`zwaan_moe_streaming.h:78-109`).
- **Memory Ownership**: Owns ring VRAM buffers, per-slot pinned staging, events, and optional dedicated `transfer_backend_`.
- **Runtime Cost**: Whole-layer H2D DMA overlapped with previous layer compute; `record_routing_selections` allocates `std::vector<uint8_t> seen(n_exp)` per call (`zwaan_moe_streamer.cpp:809`).
- **Failure Modes**: `OutOfBudget`, `SwapPressure`, `TransferFailed`, `Cancelled` (with deterministic test fault injection `:178`).
- **Tests**: `tests/cpp/test_zwaan_z43_moe_qsa.cpp` (CMake), `bench_zwaan_z43.cpp` (not in CMake).
- **Technical Debt**: 857L (>800L); `mmap_stage_buf_` declared & freed (`zwaan_moe_streamer.h:270`, `.cpp:106-111`) but never allocated; wired only into `zwaan_qwen2_layer_major.cpp` (not split-exec).
- **Cross-Platform Behavior**: Falls back to synchronous `ggml_backend_tensor_set` when dedicated transfer stream or pinned staging is unavailable (`zwaan_moe_streamer.cpp:627-636`).

---

## Subsystem 21 — Expert Cache & PLE Storage

### Module Card: `zwaan_expert_cache.{h (601L), cpp (781L), _lfu.cpp (634L)}` `[RE-AUDIT AFTER Z9: #45 G4 MoE serving]`
- **Purpose**: Device-side SoA arena caching routed MoE experts (`Off`, `Static` from `ARGETRC v1`, or decayed `Lfu` with single background DMA promoter thread).
- **Inputs / Outputs**: `NativeWeightModel`, `ExpertCacheConfig`, routing top-k -> `O(1)` lock-free slot lookup (`lookup_and_acquire`) + background promotions + reactive `enforce_vram_reserve`.
- **Dependencies**: `zwaan_admission.h`, `zwaan_routing_trace.h`, `zwaan_weight_loader.h`, `zwaan_repack_loader.h`, `ggml-backend`.
- **Invariants**: State machine `Free -> Promoting -> Ready -> InUse -> Evicting -> Free`; copies raw GGUF slices via `read_tensor_slice` (never `CPU_REPACK` scrambled buffers, `zwaan_expert_cache.cpp:111-118`); publication order writes metadata -> `resident_slots_++` -> `lookup_` -> `state=Ready` (`zwaan_expert_cache_lfu.cpp:464-475`); null-event fallback uses full compute-backend sync (`:423-426`); reactive shrink frees deficit + 16 MiB hysteresis (`zwaan_expert_cache.cpp:592-631`).
- **Memory Ownership**: Owns GPU SoA `arena_buf_`, single ~3.19 MiB pinned host `stage_buf_` (64B-aligned pieces), per-slot `use_event`/`ready_event`, dedicated `xfer_backend_`, and promoter `std::thread`.
- **Runtime Cost**: `O(1)` atomic hit check on decode; **`O(n_layers * n_experts)` float decay loop every token** (`zwaan_expert_cache_lfu.cpp:129-135`); **`O(capacity)` linear victim scan** (`:194-211`); 50 ms sleep instantaneous PSI re-probe on init (`zwaan_expert_cache.cpp:525-538`).
- **Failure Modes**: Profile rejected / low VRAM / OOM -> fail-closed `active()==false` (CPU fallback) rather than crashing `Qwen2Runner::create`.
- **Tests**: `tests/cpp/test_zwaan_expert_cache.cpp`, `test_zwaan_expert_cache_gpu.cpp`, `test_zwaan_expert_cache_hardening_gpu.cpp` (all CMake).
- **Technical Debt**: Warm-start comment (`zwaan_expert_cache.cpp:628`) says "proportional to normalized rank" but sets flat `2.0f`; `try_fill_free_slots_for_prefill` only fires when `capacity >= total_model_experts` (`zwaan_expert_cache_lfu.cpp:339`).
- **Cross-Platform Behavior**: Pure `ggml_backend_*` events/streams; falls back to pageable staging + full sync if pinned/events unavailable.

### Module Card: `zwaan_ple_storage.{h (406L), cpp (838L)}`, `zwaan_ple_io_{internal.h (106L), io.cpp (442L), platform.cpp (461L)}` `[RE-AUDIT AFTER Z8: BRANCH-PLE-01 @ f2b3614]`
- **Purpose**: Model-agnostic storage-backed bounded row cache for large quantized PLE/n-gram embedding tables (e.g., Qwen4 10.99 GiB `IQ4_NL`, Gemma-4-E4B 1.85 GiB `Q5_K`) with sorted, page-coalesced multi-threaded positional I/O.
- **Inputs / Outputs**: `TensorDesc`/shard + `ZwaanHostMemorySnapshot` + `row_ids[]` -> raw quantized rows in caller buffer (sync `gather_batch` or async `prefetch_async` + `wait_and_gather`).
- **Dependencies**: `zwaan_admission.h`, `zwaan_gguf_loader.h`, `zwaan_platform.h`.
- **Invariants**: Immediate-admit CLOCK/LRU flat open-addressed table with backward-shift deletion (zero tombstones, `zwaan_ple_storage.cpp:315-368`; NO 2-hit/TinyLFU filter). Dynamic policy `select_ple_residency_policy` (`:120-182`) picks `RamResident` only if `2 * dynamic_os_reserve` remains; otherwise bounded cache clamped `[64 MiB, 512 MiB]` (`zwaan_ple_storage.h:118-119`). If `RamResident && !allow_mmap_ram_resident`, falls back to bounded pread cache capped at `512 MiB` (`zwaan_ple_storage.cpp:507-515`). Strict EOF/short-read fail-closed.
- **Memory Ownership**: Owns raw quantized row `arena_`, hash index, persistent I/O worker pool (`clamp(phys*2, 2, 8)` workers, `zwaan_ple_io.cpp:39-43`), and single prefetch coordinator thread.
- **Runtime Cost**: Hot-path heap churn: `gather_batch` allocates `UniqueMiss`/`DupCopy` vectors + `std::unordered_map` per call (`zwaan_ple_storage.cpp:608-610`); `prefetch_loop` allocates fresh `std::vector<uint8_t>` per token (`:224-242`); `*_i32` overloads allocate `std::vector<uint64_t>` (`:712,787`). Unmerged `sprint/z7.0-ple-experiment @ f2b3614` (`ZWAAN_PLE_CONT=1`) tracks follow-up.
- **Failure Modes**: Negative/OOB row ID, overflow, short/EOF read, or cancelled batch -> fail-closed error (never zero-fills destination).
- **Tests**: `tests/cpp/test_zwaan_ple_storage.cpp` (CMake).
- **Technical Debt**: `zwaan_ple_storage.cpp` 838L (>800L); `PortableFallback` re-opens `std::ifstream` on every `read_exact_pos` call (`zwaan_ple_io_platform.cpp:419-434`).
- **Cross-Platform Behavior**: Linux `pread` + interior-page `POSIX_FADV_DONTNEED` (optional aligned `O_DIRECT`); macOS `pread` + `F_NOCACHE`; Win32 `CreateFileW` + `FILE_FLAG_OVERLAPPED` **without `FILE_FLAG_NO_BUFFERING`**, blocking synchronously per request via `GetOverlappedResult(..., TRUE)` (`zwaan_ple_io_platform.cpp:288,358-366`); `drop_interior_pages` is Linux-only (`:444-458`).

---

## Subsystem 24 (C++ Side) — Adaptive Residency

### Module Card: `zwaan_residency.{h (163L), cpp (472L)}` & `zwaan_adaptive_exec.h` (495L) `[RE-AUDIT AFTER Z8: #28/#96]`
- **Purpose**: Tracks five memory residency domains, performs safe interior-page mmap reclaim, probes hardware bandwidth/compute speeds, and computes op-offload hysteresis + thermal-capped thread counts.
- **Inputs / Outputs**: Mapped pointer ranges -> reclaim counts & `mincore()` residency bytes; hardware micro-probes -> `AdaptiveHwProfile`, `select_cpu_threads`, `estimate_op_offload`.
- **Dependencies**: `zwaan_platform.h`, `zwaan_admission.h`, OS `madvise`/`posix_fadvise`/`mincore`.
- **Invariants**: `reclaim_mapped_file_range_detailed` touches **interior whole pages only** (`zwaan_residency.cpp:78-126`). `estimate_op_offload` uses birthday-paradox expert uniqueness with IQR-scaled hysteresis `[5%, 25%]` (`zwaan_adaptive_exec.h:103-175`).
- **Memory Ownership**: Stateless utilities + lightweight domain registry struct.
- **Runtime Cost**: `probe_adaptive_hardware` runs 16 MiB PCIe H2D, 32 MiB DDR, and quantized matmul `K=2048,M=8192,N=32` (`zwaan_adaptive_exec.h:192-368`). `select_cpu_threads` defaults decode to `physical_cores`, batch to `logical_cores`, with 85C/92C thermal caps (`:386-434`).
- **Failure Modes**: Unsupported OS reclaim/mincore returns 0/no-op safely without corrupting adjacent tensors.
- **Tests**: Exercised via `test_zwaan_resource_ownership.cpp` (not in CMake) and `test_zwaan_z43_moe_qsa.cpp` (CMake).
- **Technical Debt**: Potential policy conflict between C++ adaptive residency/expert-cache shrink and Rust `adaptive_control/controller.rs` + `safety_floor.rs` (see `01a` S24 & `03-dead-code-and-consolidation.md`).
- **Cross-Platform Behavior**: Linux `MADV_COLD`+`MADV_DONTNEED`+optional `POSIX_FADV_DONTNEED` (`zwaan_residency.cpp:101-114`); macOS `MADV_FREE` (`:97`, no fadvise); Win32 no-op; `mincore()` Linux/macOS (`:146-156`).

---

## Subsystem 26 (C++ Side) — Error Handling `[RE-AUDIT AFTER Z9: #30/#31]`

- **Exception firewall**: Every `ZWAAN_API` function in `zwaan_native_abi_{lifecycle,exec}.cpp` and `llama_ref_{lifecycle,exec}.cpp` catches `const std::exception &` and `...`, writes `thread_local g_last_error` (`zwaan_native_abi_lifecycle.cpp:18-22`), and returns `zwaan_status_t` (0–10, `include/zwaan_engine.h:94-106`).
- **Status mapping**: `map_exec_status` (`zwaan_native_abi_internal.h:78-91`) translates 8 `ExecStatus` variants -> `zwaan_status_t` (`ContextOverflow -> INVALID_ARGUMENT`). Model-load errors still rely on substring matching (`zwaan_native_abi_lifecycle.cpp:387-400`).
- **Fail-closed guards**: `SingleThreadOwner` rejects concurrent context entry (`zwaan_expert_cache.h:78-127`); explicit backend requests refuse silent CPU fallback (`zwaan_native_abi_lifecycle.cpp:367-372`); `zwaan_context_create_paged` rejects MoE at G3 ABI boundary (`:530` -> `zwaan_paged_kv_caps.cpp:120`); short/EOF PLE reads never zero-fill (`zwaan_ple_io_platform.cpp:402-412`).
- **Context invalidation**: Unrecoverable rollback/overwrite/abort failures set `invalidated_.store(true, release)` (`zwaan_qwen2_eval.cpp:185-188,744-750`, `zwaan_qwen2_lifecycle_seq.cpp:810-813,952-956`); subsequent calls return `ZWAAN_STATUS_CONTEXT_INVALID` until caller destroys the context.

---

## Subsystem 27 (C++ Side) — Shutdown & Cleanup `[RE-AUDIT AFTER Z8: #43 G5 retirement & WATCHLIST-01]`

- **Required caller hierarchy** (`include/zwaan_engine.h:16-21`): destroy all `zwaan_context_t` -> `zwaan_model_t` -> `zwaan_engine_t`; freeing `NULL` is a safe no-op (`zwaan_native_abi_lifecycle.cpp:224,429,595`).
- **Abort callback teardown barrier**: `zwaan_context_set_abort_callback` spins/yields until any in-flight callback exits (`zwaan_qwen2_lifecycle_seq.cpp:557-566`), guaranteeing caller `user_data` safety after clear/free.
- **Worker / stream / pool teardown**:
  1. `PleStorageTable::close()` sets `pf_stop_` + `cancel_flag_`, joins coordinator outside lock, then shuts down `PleIoReader` workers (`zwaan_ple_storage.cpp:188-205,370-384`).
  2. `ExpertCache::destroy()` stops promoter thread, syncs compute & transfer streams, frees events & GPU arena, frees `xfer_backend_` (`zwaan_expert_cache.cpp:53-90`).
  3. `MoESplit*Executor::destroy()` flushes cache promotions, syncs GPU, frees subgraphs + `gallocr`s + IO/pinned staging (`zwaan_moe_split_exec.cpp:86-118`, `zwaan_moe_split_hybrid.cpp:459-468,502-516`).
  4. `Qwen2Runner` detaches persistent threadpool from backends **before** freeing backends, then destroys threadpool (`zwaan_qwen2_runner.cpp:60-70`).
  5. `NativeWeightModel` destroys in reverse member order (`zwaan_weight_loader.h:228-235`), unmapping shards and closing fds.
- **Engine refcount & backend unload gap**: `g_engine_refcount` guards one-time backend load (`zwaan_native_abi_lifecycle.cpp:68-69,181-189,227-229`) — **never unloads** `s_loaded_mods`/`s_dll_dir_cookies` (`zwaan_backend_loader.h:158-163`), keeping backend shared libraries mapped for process lifetime. `llama_ref_lifecycle.cpp:317-319` calls `llama_backend_free()` when `g_engine_count` hits 0.

---

## Cross-Cutting Re-Audit Index

| Marker | Wave / Issue | Affected Subsystems / Files | Trigger to Re-Audit |
|---|---|---|---|
| `WATCHLIST-01` | Z8 (`#27`) | S4 (`zwaan_gguf_loader.cpp` 966L), S11 (`zwaan_qwen2_lifecycle_seq.cpp` 992L), S27 | Split/refactor before exceeding 1000L ceiling |
| `G3-ABI-GUARD` | Z8 (`#28`/`#96`) | S4, S8, S10, S12 (`zwaan_native_abi_lifecycle.cpp:343-346,500-507,530`), S13, S16, S17, S20, S24 | When `n_cpu_moe`/`tensor_overrides`/`P3`/MoE paged KV lift; >=48GB RAM & Windows beta.5 gates |
| `ARCH-EXPANSION` | Z8 (`#26`, `#27`, `#37`, `#51`–`#55`) | S5 (`zwaan_gguf_kv.cpp`), S6 (`zwaan_arch_desc.cpp`, `zwaan_arch_hybrid_desc.cpp`), S7 (`zwaan_tokenizer.cpp`), S15 | MLA (`#51`), `prune_shared` (`#52`), MXFP4/sinks/LongRoPE/grouped MoE (`#53`), tokenizers/templates (`#54`), HC/looped (`#55`), real Qwen3-Next/Mamba/RWKV7 (`#27`), ternary/Q4_0 (`#37`) |
| `PACKED-KV-STATE` | Z8 (`#32`) | S19 (`zwaan_kv_cache.cpp`, `zwaan_recurrent_*`) | If packed/compressed KV or recurrent state lands |
| `G5-RETIREMENT` | Z8 (`#43`) | S12 (`llama_ref_*`, `argus_abi_compat.cpp`, `include/argus_engine.h`, `argus_cache/csrc/` 24 files), S27 | After G5 deletes legacy ARGUS / libllama adapters |
| `BRANCH-PLE-01` | Z8 (`sprint/z7.0-ple-experiment @ f2b3614`) | S4 (`zwaan_weight_loader.cpp`), S21 (`zwaan_ple_storage.cpp`) | When unmerged `ZWAAN_PLE_CONT=1` branch lands or closes |
| `PAGED-BLKTBL-ABI` | Z9 (`#30`) | S9 (`zwaan_paged_kv_alloc.cpp`), S11, S12 (`zwaan_native_abi_exec.cpp:488`), S17 (`zwaan_qwen2_graph.cpp`), S18 (`zwaan_kv_policy.h`), S19 (`zwaan_paged_kv_*`), S26 | True block-table paged attn vs dense `KQ_mask`; non-FA drift `0.4457`; `[ABI-APPROVAL-NEEDED #1/#2]` |
| `STATE-SERIALIZE` | Z9 (`#31`) | S11, S12, S19 (`zwaan_paged_kv_*`, `zwaan_recurrent_*`), S26 | When `[ABI-APPROVAL-NEEDED #3]` persistent KV/hybrid serialization lands |
| `SERVING-MULTI-GPU` | Z9 (`#44`, `#45`) | S14, S19, S20 (`zwaan_moe_split_*`), S21 (`zwaan_expert_cache*.cpp`) | Multi-GPU/speculative/structured output (`#44`), G4 MoE serving & cross-request prefix reuse (`#45`) |
