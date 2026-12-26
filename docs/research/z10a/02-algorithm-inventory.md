# Z10-A.2 — Algorithm Inventory (`origin/main @ 6c909ff7`)

> **Snapshot:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (read-only static audit; zero production edits)  
> **Scope:** `engine/`, `rust/crates/{zwaan-core,zwaan-cli,zwaand}/`, `zwaan/`  
> **Invariants:** 47 frozen `zwaan_*` C ABI symbols (`include/zwaan_engine.h`), zero `libllama`, zero `libgomp`, unpatched CUDA/local Z6–Z7 GGML `1579b02` (CPU CI/release workflows + `scripts/build_backend.sh:162` apply `engine/patches/ggml-cpu-q40-repack-pr33386.patch`).  
> **Epistemic labels:** `[VERIFIED-SRC]` = directly observed in source at `file:line`; `[MEASURED-REF]` = cited from `handoffs/z77-to-z10a-issues.json`; `[ESTIMATED]` = analytical cost from complexity/code shape (unmeasured on target hardware).

## 1. Classification Summary (38 Algorithms)

| Classification | Count | IDs |
|---|---|---|
| `KEEP` | 13 | ALG-01, ALG-02, ALG-04, ALG-05, ALG-19, ALG-22, ALG-25, ALG-26, ALG-28, ALG-32, ALG-33, ALG-36, ALG-38 |
| `SIMPLIFY` | 11 | ALG-03, ALG-06, ALG-11, ALG-12, ALG-13, ALG-17, ALG-23, ALG-29, ALG-30, ALG-31, ALG-34 |
| `CONSOLIDATE` | 5 | ALG-07, ALG-08, ALG-09, ALG-35, ALG-37 |
| `REPLACE_CANDIDATE` | 4 | ALG-14, ALG-15, ALG-18, ALG-20 |
| `NEEDS_MEASUREMENT` | 4 | ALG-10, ALG-16, ALG-24, ALG-27 |
| `EXPERIMENTAL` | 1 | ALG-21 |
| `REMOVE_CANDIDATE` | 0 | (None pass mandatory safety gate unblocked; build-gated legacy shims audited in `03-dead-code-and-consolidation.md` §4.) |

*(Exact tally verified below: 13 `KEEP` + 11 `SIMPLIFY` + 5 `CONSOLIDATE` + 4 `REPLACE_CANDIDATE` + 4 `NEEDS_MEASUREMENT` + 1 `EXPERIMENTAL` + 0 `REMOVE_CANDIDATE` = **38**.)*

| ID | Algorithm | Primary Source (`file:line`) | Path | Class |
|---|---|---|---|---|
| ALG-01 | GGUF parse + 64 KiB `pread` cache | `engine/src/zwaan_gguf_loader.cpp:65-115,233` | Startup | `KEEP` |
| ALG-02 | GGUF SHA-256 (`pread_exact`) + sampled FP | `engine/src/zwaan_gguf_digest.cpp:59-140,180-365` | Startup | `KEEP` |
| ALG-03 | Tensor FNV-1a 64-bit content hash | `engine/src/zwaan_gguf_loader.cpp:925-964` | Startup/Check | `SIMPLIFY` |
| ALG-04 | Tensor `unordered_map` + safe KV lookup | `engine/src/zwaan_gguf_loader.cpp:679-683`; `zwaan_gguf_kv.cpp:15-150` | Startup | `KEEP` |
| ALG-05 | Weight materializer & lazy mmap/pread | `engine/src/zwaan_weight_loader.cpp:65-155,202-327` | Startup | `KEEP` |
| ALG-06 | `CPU_REPACK` loader + overlap guard | `engine/src/zwaan_repack_loader.cpp:61-81,189-260` | Startup | `SIMPLIFY` |
| ALG-07 | Native memory footprint estimator | `engine/src/zwaan_memory_estimate.cpp:41-193` | Startup | `CONSOLIDATE` |
| ALG-08 | Adaptive candidate planner & ranker | `rust/.../planner/adaptive.rs:581`; `candidates.rs:310-640` | Startup | `CONSOLIDATE` |
| ALG-09 | Legacy VRAM budget planner | `rust/.../vram_planner.rs:113-235` | Startup | `CONSOLIDATE` |
| ALG-10 | PLE storage cost & hit-rate heuristic | `rust/.../planner/ple_cost.rs:27-89` | Startup | `NEEDS_MEASUREMENT` |
| ALG-11 | `ModelWeightStore` & `ZwaanBufferPool` | `engine/src/zwaan_buffer_pool.cpp:78-282` | Startup/Alloc | `SIMPLIFY` |
| ALG-12 | `ResidencyController` madvise/reclaim | `engine/src/zwaan_residency.cpp:51-108,264-440` | Startup/Mem | `SIMPLIFY` |
| ALG-13 | Contiguous KV batch plan & SWA ring | `engine/src/zwaan_kv_cache.cpp:524-620` | Hot | `SIMPLIFY` |
| ALG-14 | Paged KV slab alloc & FA 256-row pad | `engine/src/zwaan_paged_kv_alloc.cpp:458-537`; `zwaan_qwen2_create.cpp:265-273` | Startup/Hot | `REPLACE_CANDIDATE` |
| ALG-15 | Paged KV dense `KQ_mask` fill | `engine/src/zwaan_qwen2_eval.cpp:564-668` | Hot | `REPLACE_CANDIDATE` |
| ALG-16 | Paged KV tail-first compaction | `engine/src/zwaan_paged_kv_compact.cpp:96-184` | Maintenance | `NEEDS_MEASUREMENT` |
| ALG-17 | Paged KV tier migrate & evict/demote | `engine/src/zwaan_paged_kv_share.cpp:551-586`; `zwaan_paged_kv_migrate.cpp:44-144` | Pressure/Hot | `SIMPLIFY` |
| ALG-18 | Paged KV prefix attach & seal | `engine/src/zwaan_paged_kv_share.cpp:453-543` | Prefill | `REPLACE_CANDIDATE` |
| ALG-19 | MoE split decode fused subgraphs | `engine/src/zwaan_moe_split_exec.cpp:594-760` | Hot | `KEEP` |
| ALG-20 | MoE split prefill (per-layer rebuild) | `engine/src/zwaan_moe_split_prefill.cpp:450-700` | Prefill | `REPLACE_CANDIDATE` |
| ALG-21 | MoE split hybrid (SSM/QSA/PLE) | `engine/src/zwaan_moe_split_hybrid.cpp:528-858`; `_hybrid_graphs.cpp:127-282` | Hot (Hybrid) | `EXPERIMENTAL` |
| ALG-22 | P3 double-buffered MoE streamer | `engine/src/zwaan_moe_streamer.cpp:55-85,400-549` | Prefill | `KEEP` |
| ALG-23 | Expert cache (`Static` / decayed `Lfu`) | `engine/src/zwaan_expert_cache.cpp:346-735`; `_lfu.cpp:23-283,400-578` | Hot | `SIMPLIFY` |
| ALG-24 | Dynamic `op_offload` cost switch | `engine/src/zwaan_qwen2_eval.cpp:239-290` | Hot/Prefill | `NEEDS_MEASUREMENT` |
| ALG-25 | PLE hash table & backward-shift clock | `engine/src/zwaan_ple_storage.cpp:44-83,214-363,543-725` | Hot (PLE) | `KEEP` |
| ALG-26 | PLE coalesced positional I/O | `engine/src/zwaan_ple_io.cpp:39-140` | Hot (PLE) | `KEEP` |
| ALG-27 | Persistent GGML CPU thread pool | `engine/include_internal/zwaan_cpu_threadpool.h:28-100` | Hot | `NEEDS_MEASUREMENT` |
| ALG-28 | Execution-verified CPU ISA probe | `engine/src/zwaan_cpu_isa.cpp:51-77,436-488` | Startup | `KEEP` |
| ALG-29 | P-core affinity & sysfs temp poll | `engine/include_internal/zwaan_platform.h:780-861`; `zwaan_qwen2_eval.cpp:220-236` | Hot (1/32 tok) | `SIMPLIFY` |
| ALG-30 | BPE tokenizer + special-token split | `engine/src/zwaan_tokenizer.cpp:333-664`; `zwaan_unicode_tables.h:42-80` | Prefill/Prompt | `SIMPLIFY` |
| ALG-31 | Logits sampling & stop-seq holdback | `engine/src/zwaan_sampling.cpp:17-402` | Hot (Decode) | `SIMPLIFY` |
| ALG-32 | Scheduler policy & lock-free seqlock | `rust/.../scheduler/policy.rs:150-246,350-411` | Hot (Serve) | `KEEP` |
| ALG-33 | Scheduler preemption victim select | `rust/.../scheduler/preemption.rs:68-140` | Pressure | `KEEP` |
| ALG-34 | Radix prefix cache & tenant isolation | `rust/.../prefix_cache/trie.rs:33-160`; `mod.rs:127-257,590-665` | Prefill/Serve | `SIMPLIFY` |
| ALG-35 | Closed-loop 3-band controller + floor | `rust/.../adaptive_control/controller.rs:27-140`; `safety_floor.rs:7-155` | Control (Poll) | `CONSOLIDATE` |
| ALG-36 | Multi-threaded L3-exceeding DDR sweep | `rust/.../hw_discovery/bandwidth.rs:16-160` | Startup/CLI | `KEEP` |
| ALG-37 | GPU/OS telemetry & discovery probes | `rust/.../telemetry/gpu.rs:403-530`; `hw_discovery/gpu.rs:233-291` | Startup/Poll | `CONSOLIDATE` |
| ALG-38 | Bearer auth, body limit, SSE relay | `rust/.../zwaand/src/{auth,body_limit,openai,inprocess_http}.rs` | Hot (HTTP) | `KEEP` |

---

## 2. Detailed 11-Dimension Algorithm Cards

Each card lists dimensions `1–11`: **(1) Big-O time | (2) Practical cost | (3) Memory | (4) Cache locality | (5) Branch behavior | (6) Sync overhead | (7) Allocations | (8) Data movement | (9) Accuracy | (10) HW assumptions | (11) Alternatives**.

### A. Model Loading, Identity & Memory Estimation

#### ALG-01 — GGUF Header/Tensor Parser & 64 KiB Read-Ahead `pread_callback` · `KEEP`
- **Source:** `engine/src/zwaan_gguf_loader.cpp:65-115,233,593,654` `[VERIFIED-SRC]`
- 1. $O(K + T + B_{\text{meta}})$ over KV keys, tensors, and header bytes; cache hit $O(1)$.
- 2. Startup only `[ESTIMATED]`: 64 KiB buffer collapses ~500K positional reads on 262K vocabs (comment line 71) to a few hundred syscalls.
- 3. $O(1)$ scratch (`65536` B stack/state buf) + $O(T)$ `TensorDesc` vector.
- 4. Excellent sequential locality across contiguous metadata records.
- 5. Highly predictable cache-hit fast path (`cur >= cache_off && cur < cache_off + cache_len`).
- 6. None (single-threaded shard open).
- 7. Header/KV strings allocated once per metadata item during open.
- 8. SSD/page-cache -> user `cache_buf` -> `dst` (double copy for `<64 KiB` slices; direct `pread_exact` for `>=64 KiB`).
- 9. Exact; checked overflow (`checked_mul_u64`/`checked_add_u64`, lines 32-50) prevents wrap.
- 10. Assumes POSIX `pread` or Win32 positional read wrapper (`platform::FileMapping`).
- 11. `mmap` header parsing (rejected to avoid faulting huge pages into `RssFile`); `io_uring` (unnecessary on startup).

#### ALG-02 — GGUF Digest (`pread_exact` Full SHA-256 + 4×4 KiB Sampled FP + Stat Sig) · `KEEP`
- **Source:** `engine/src/zwaan_gguf_digest.cpp:59-140,180-365` `[VERIFIED-SRC]`
- 1. Full SHA-256: $O(F)$ over file bytes; sampled FP: $O(1)$ (4 windows × 4 KiB = 16 KiB); stat sig: $O(S_{\text{shards}})$ FNV-1a.
- 2. Startup only `[ESTIMATED]`: full SHA-256 on 15 GiB SSD model takes ~10–30 s (SATA 500–550 MB/s) unless cached; sampled/stat path <1 ms.
- 3. $O(1)$ (`kScratchBufferBytes = 64 KiB`, SHA-256 state 32 B).
- 4. Sequential 64 KiB blocks; high L1/L2 locality in compression loop.
- 5. Unrolled fixed 64-round loop; branchless bit ops.
- 6. Cached identity guarded by metadata check; zero hot-path sync.
- 7. One 64 KiB buffer + hex `std::string`s per digest call (`build_instance_scoped_id`, lines 89-99).
- 8. SSD/page-cache -> DRAM via `pread_exact` (avoids `RssFile` mmap growth, line 209).
- 9. Exact cryptographic SHA-256 for verified mode; sampled/stat mode is non-cryptographic cache key.
- 10. Scalar portable C++ SHA-256 (no SHA-NI / ARMv8 Crypto dispatch).
- 11. Hardware SHA-NI/OpenSSL/ring SHA-256 (4–10× faster on full-file mode, adds dep or ISA dispatch).

#### ALG-03 — Per-Tensor FNV-1a 64-bit Content Hash · `SIMPLIFY`
- **Source:** `engine/src/zwaan_gguf_loader.cpp:925-964` `[VERIFIED-SRC]`
- 1. $O(B_{\text{tensor}})$ byte-by-byte loop (`h ^= data[i]; h *= prime`).
- 2. Startup/verification only `[ESTIMATED]`: byte-serial FNV-1a stalls on multiply dependency chain (~0.5–1 GB/s/core vs >10 GB/s XXH3/CRC32C).
- 3. $O(1)$ if mapped; allocates `1 MiB` `std::vector<uint8_t>` chunk if unmapped (line 942).
- 4. Sequential linear scan; L1-friendly.
- 5. Tight loop; single branch on `tensor_data(desc)`.
- 6. None.
- 7. Heap `1 MiB` vector per unmapped tensor hash call (line 942).
- 8. DRAM or SSD -> DRAM (`pread_exact` loop).
- 9. Non-cryptographic 64-bit hash; weak avalanche on structured zero/quant padding vs XXH3.
- 10. Scalar 64-bit integer multiply; CPU only.
- 11. Reuse caller-supplied scratch buffer + XXH3/wyhash or slice-by-8 hash if speed matters.

#### ALG-04 — Tensor Metadata Lookup (`unordered_map`) & Safe Typed KV Lookup · `KEEP`
- **Source:** `engine/src/zwaan_gguf_loader.cpp:679-683`; `engine/include_internal/zwaan_gguf_loader.h:288`; `engine/src/zwaan_gguf_kv.cpp:15-150` `[VERIFIED-SRC]`
- 1. `find_tensor`: $O(1)$ avg / $O(T)$ worst hash lookup; `safe_kv_*` calls `gguf_find_key` which is $O(K)$ linear scan in GGML.
- 2. Startup/load only `[ESTIMATED]`: $T \sim 300\text{–}1500$, $K \sim 30\text{–}80$; negligible (<1 ms) once built.
- 3. $O(T)$ hash nodes + `std::string` keys (`tensor_index_`).
- 4. Hash-node pointer chasing (moderate L2 misses); linear KV scan sequential.
- 5. String compare + bucket chain; KV type switch predictable.
- 6. Read-only post-`open()`, zero locks.
- 7. Callers construct temporary `std::string` keys (`zwaan_weight_loader.cpp:224-226,295,327`; `zwaan_expert_cache.cpp:385`).
- 8. DRAM only.
- 9. Exact; strict `gguf_get_kv_type()` check prevents `GGML_ABORT` (`zwaan_gguf_kv.cpp:2`).
- 10. Standard C++17 `std::unordered_map`.
- 11. Transparent `std::string_view` hash/equal (C++20) or flat open-addressing map to drop temp `std::string` allocs.

#### ALG-05 — Weight Materialization & Lazy `mmap`/`pread` Loader · `KEEP`
- **Source:** `engine/src/zwaan_weight_loader.cpp:65-155,202-327` `[VERIFIED-SRC]`
- 1. $O(T)$ pass over tensors with $O(1)$ `find_tensor` binding; `should_defer_ple_binding` scans `gguf.tensors()` once (line 80).
- 2. Startup only `[ESTIMATED]`: dominated by SSD/DRAM/PCIe copy of offloaded non-expert trunk weights.
- 3. $O(T)$ GGML tensor headers + offloaded GPU/host buffers.
- 4. Linear tensor order matches file layout on sequential shards.
- 5. Architecture/role predicates (`is_ple`, `is_gpu`, `repack`).
- 6. None during init; immutable post-load (`ModelWeightStore`).
- 7. One-time metadata vectors and name sets.
- 8. SSD -> DRAM (optional) -> VRAM H2D for GPU-offloaded layers; zero-copy `mmap` for lazy CPU tensors.
- 9. Exact bit-preserving copy with `checked_mul_add_size` overflow guards (lines 20-55).
- 10. Assumes unified GGML backend buffer API; works across CUDA/ROCm/Vulkan/Metal/CPU.
- 11. Async pipelined DMA upload during shard read (minor startup gain on small 4 GB trunk).

#### ALG-06 — `CPU_REPACK` Loader & Non-Repack Page-Overlap Guard · `SIMPLIFY`
- **Source:** `engine/src/zwaan_repack_loader.cpp:21-100,126-260` `[VERIFIED-SRC]`
- 1. `range_overlaps_non_repacked` (lines 61-81): $O(R \cdot S)$ nested scan over repacked $R$ vs non-repacked $S$ tensors!
- 2. Startup only (default OFF via `ZWAAN_CPU_REPACK=1`, line 199-200) `[ESTIMATED]`: overlap check sub-ms for $R,S<2000$, but repack itself writes multi-GB anonymous RAM (known historical swap regression if headroom insufficient).
- 3. Peak anonymous RAM = `total_repack_bytes` + `max_source_bytes` staging; `std_cpu_list` duplicated by value (`out_remaining_cpu = cpu_list`, line 197).
- 4. Sequential copy per tensor; page-aligned eviction check.
- 5. Env/ISA/buft early exits (`probe_cpu_isa_verified().supports_cpu_repack()`, line 209).
- 6. Parallel repack workers bounded by `default_repack_workers`.
- 7. Vectors: `repack_list`, `std_cpu_list`, `placements`, per-worker `tmp_read`.
- 8. File mmap/DRAM -> anonymous `CPU_REPACK` buffer; optional `madvise`/`fadvise` reclaim of clean sources.
- 9. Exact weight repack (layout transform only; `ggml` interleaved dot-product format).
- 10. Requires AVX2/AVX-512/NEON `CPU_REPACK` buft; skipped silently if unavailable.
- 11. Sort `std_cpu_list` intervals by `(shard_index, file_offset)` + binary search ($O((R+S)\log S)$) instead of $O(R\cdot S)$; deduplicate overlap logic with `zwaan_residency.cpp:358`.

#### ALG-07 — Native Memory Footprint Estimator · `CONSOLIDATE`
- **Source:** `engine/src/zwaan_memory_estimate.cpp:41-193` `[VERIFIED-SRC]`
- 1. $O(T_{\text{layers}})$ pass over global + per-layer tensors; calls `probe_mapped_file_residency` (`mincore`) per CPU mmap expert tensor (line 111).
- 2. Startup/query `[ESTIMATED]`: `mincore` syscall across GBs of expert tensors can take ms.
- 3. $O(1)$ accumulator struct + `mincore` bit-vector per tensor.
- 4. Good across layer structs; `find_tensor(t->name)` lookup per expert tensor (line 108).
- 5. Branch per tensor role/device (`is_device_tensor`, `CPU_REPACK` string compare line 98).
- 6. None.
- 7. Temp `mincore` vector inside `probe_mapped_file_residency` (platform helper).
- 8. DRAM metadata only (kernel page-table walk via `mincore`).
- 9. Approximate runtime workspace; exact for already-allocated weight tensors.
- 10. `mincore` Linux/macOS; unavailable/fallback on Windows.
- 11. Consolidate single formula with Rust `planner/native_plan.rs` & `vram_planner.rs` (single source of truth).

#### ALG-08 — Adaptive Execution Candidate Planner & Multi-Objective Ranker · `CONSOLIDATE`
- **Source:** `rust/crates/zwaan-core/src/planner/{adaptive.rs:581,adaptive_cost.rs:62-86,candidates.rs:310-640}` `[VERIFIED-SRC]`
- 1. $O(C \log C)$ over generated `(strategy, kv_type, ctx, offload)` candidate grid ($C$ typically tens to low hundreds).
- 2. Startup / CLI `zwaan plan --adaptive` `[ESTIMATED]`: <1 ms CPU.
- 3. $O(C)$ candidate structs + reason strings.
- 4. Dense `Vec` iteration, L1/L2 resident.
- 5. Data-dependent feasibility branches (`vram_req > gpu.free_vram_bytes`, `q8_0` head-dim gate).
- 6. None (pure computation over snapshot).
- 7. `Vec<String>` feasibility/rejection reasons per candidate.
- 8. DRAM only.
- 9. Analytical estimate (`PERFORMANCE_BASIS_ANALYTICAL = "analytical_estimate_not_measured"`, `candidates.rs:32`) — Rust planner lacks an active PCIe H2D/D2H probe (C++ `engine/include_internal/zwaan_adaptive_exec.h:206-242` already runs a pinned 16 MiB H2D-only probe, missing D2H / Rust bridge; `#29` `[MEASURED-REF]`).
- 10. Uses fallback constants (`FALLBACK_DDR_GBS=24.0`, `FALLBACK_PCIE_PINNED_GBS=3.0`, `FALLBACK_VRAM_BW_DISCRETE_GBS=192.0`, `adaptive.rs:23-26`).
- 11. Unify with `vram_planner.rs` + `zwaan_memory_estimate.cpp`; plug in active PCIe H2D/D2H probe (`#29`).

#### ALG-09 — Legacy VRAM Budget Planner · `CONSOLIDATE`
- **Source:** `rust/crates/zwaan-core/src/vram_planner.rs:113-235` `[VERIFIED-SRC]`
- 1. $O(1)$ arithmetic over model layout + KV/overhead estimates.
- 2. Startup / subprocess CLI `[ESTIMATED]`: <0.1 ms.
- 3. $O(1)$ struct.
- 4. Stack-only scalar math.
- 5. Mode/backend branches.
- 6. None.
- 7. Minimal `Result`/`String` error path.
- 8. DRAM only.
- 9. Approximate; duplicates `planner/adaptive.rs` & `planner/mod.rs` logic with diverging reserve/overhead constants.
- 10. Assumes NVIDIA/discrete VRAM semantics unless overridden.
- 11. Thin delegate directly to `planner::adaptive` / `planner::mod` (retain public fn signature for callers).

#### ALG-10 — PLE Storage Cost & Hit-Rate Heuristic · `NEEDS_MEASUREMENT`
- **Source:** `rust/crates/zwaan-core/src/planner/ple_cost.rs:27-89` `[VERIFIED-SRC]`
- 1. $O(1)$ piecewise step function over `cache_bytes` and `storage_seq_read_gbs`.
- 2. Startup only `[ESTIMATED]`: <10 µs.
- 3. $O(1)$.
- 4. Register-only math.
- 5. 5-step cache-size threshold ladder (`32/16/8/>0 MiB` -> `0.69/0.65/0.60/0.50`, lines 67-77).
- 6. None.
- 7. None.
- 8. None.
- 9. Approximate step-function; ignores vocab size, zipf skew, and row-size mismatch across models; hardcodes `DEFAULT_PLE_COLD_BATCH_16_MS = 1.50` (`adaptive.rs:42`).
- 10. Assumes SATA-like 0.50 GB/s baseline; rotational penalty hardcoded `10.0×` (line 79).
- 11. Calibrated continuous hit-rate curve from `PleStorageTable::stats()` across NVMe/SATA/RAM tiers.

### B. Buffer Management, Residency & KV Cache

#### ALG-11 — `ModelWeightStore` & `ZwaanBufferPool` Best-Fit Allocator · `SIMPLIFY`
- **Source:** `engine/src/zwaan_buffer_pool.cpp:78-282` `[VERIFIED-SRC]`
- 1. `acquire` & `release`: $O(S)$ linear scan over `slots_` / `entries_` (lines 139, 235).
- 2. Allocation/reacquire path (not per-token when cached) `[ESTIMATED]`: negligible for $S<64$; grows linearly if transient buffers churn.
- 3. $O(S)$ slot metadata + backed GGML buffers capped by `max_budget_bytes_`.
- 4. Sequential vector scan over `Slot` entries.
- 5. Multi-predicate filter (`!in_use && cls && buft && cap >= size && cap <= max(2x, +64KiB)`).
- 6. Single `std::mutex mu_` covering full scan + event sync (`ggml_backend_event_synchronize`, line 252).
- 7. `slots_.push_back` on miss; optional `std::string` error formatting.
- 8. Stream-ordered `event_wait` on GPU reuse; host sync on host-access reuse (lines 247-255).
- 9. Exact; bounded slack `max(2x, +64 KiB)` prevents unbounded fragmentation (line 231).
- 10. Generic GGML `buft` & events; CUDA/ROCm/Vulkan/CPU.
- 11. Size-class segregated free lists (power-of-2 / sub-buckets) + release mutex before host `event_synchronize`.

#### ALG-12 — `ResidencyController` Page Classification, `madvise` & Reclaim · `SIMPLIFY`
- **Source:** `engine/src/zwaan_residency.cpp:51-108,264-440` `[VERIFIED-SRC]`
- 1. `configure_placement`: $O(T)$; `reclaim_repacked_file_sources`: $O(R \cdot P)$ nested overlap loop (lines 358-363); `reclaim_streaming_under_pressure`: $O(T \log L)$ via `std::map<int32_t, vector<size_t>, greater>` (line 379).
- 2. Startup / memory-pressure events `[ESTIMATED]`: `madvise`/`posix_fadvise` syscalls dominate (ms per GB).
- 3. $O(T)$ `policies_` + temporary `protected_ranges` & `by_layer` map.
- 4. Poor inside `std::map` node traversal; sequential in `policies_`.
- 5. Domain switch + platform `#ifdef __APPLE__` / `__linux__`.
- 6. None (caller-serialized).
- 7. `protected_ranges` vector + `std::map` nodes on pressure reclaim.
- 8. Drops OS page-cache / clean mmap pages (forces future SSD reads if reclaimed aggressively).
- 9. Exact page-boundary alignment (inner pages only, lines 92-94, prevents clobbering adjacent live tensors).
- 10. Linux `MADV_COLD` + `MADV_DONTNEED` + `fadvise`; macOS `MADV_FREE`; Windows no-op.
- 11. Sort `protected_ranges` + binary search ($O(R\log P)$); reuse interval-overlap helper with ALG-06; replace `std::map` with flat layer vector.

#### ALG-13 — Contiguous KV Cache Batch Planner & SWA Ring · `SIMPLIFY`
- **Source:** `engine/src/zwaan_kv_cache.cpp:524-620` `[VERIFIED-SRC]`
- 1. $O(N_{\text{batch}}^2)$ duplicate `(seq_id, pos)` check (lines 538-544) + $O(K_{\text{pad}})$ free-cursor wrap & backward `hi` scan (lines 583-615).
- 2. Hot path (every eval step) `[ESTIMATED]`: tiny for decode ($N=1$), noticeable for large prefill ($N=512$) or large $n_{\text{ctx}}$.
- 3. $O(n_{\text{ctx}})$ metadata arrays (`cell_seq_id_`, `cell_pos_`) + full dense K/V slab `[n_layers, n_kv, ...]`.
- 4. Linear scans over `cell_seq_id_` (cache-friendly); quadratic check hits L1 for small $N$.
- 5. Validation branches + `swa_ring_active_` branch.
- 6. Caller-serialized (single active context eval).
- 7. `plan.kv_idxs`, `seq_ids`, `positions`, `allocated_cells` (reused if cleared, check caller).
- 8. DRAM metadata only; K/V written via `ggml_set_rows` on target backend.
- 9. Exact; atomic rollback via `abort_batch_write(plan)` on any validation error.
- 10. Backend-agnostic GGML tensor layout.
- 11. Sort/hash batch `(seq_id, pos)` when $N_{\text{batch}} > 32$ ($O(N \log N)$); maintain a free-list / `hi` high-watermark tree instead of backward scan.

#### ALG-14 — Paged KV Slab Allocator & `FATTN_KQ_STRIDE=256` Padding · `REPLACE_CANDIDATE`
- **Source:** `engine/src/zwaan_paged_kv_alloc.cpp:458-537`; `zwaan_paged_kv_seq.cpp:441-565`; `zwaan_qwen2_create.cpp:265-273`; `zwaan_qwen2_graph.cpp:591-609` `[VERIFIED-SRC]`
- 1. Alloc/lookup: $O(1)$ per row (`slot_index * block_size + off`); slab padding: `((n_ctx+255)/256)*256`.
- 2. Startup alloc + hot `ggml_set_rows` scatter write every token `[ESTIMATED]`: high under fragmentation because attention reads up to `max_slot_end * block_size`, NOT live tokens!
- 3. `total_blocks * block_size * row_bytes_all_layers` preallocated contiguous slab (GPU and/or pinned Host).
- 4. Poor under block fragmentation: sparse occupied slots spread across slab reduce FA KV cacheline/L2 utilization.
- 5. Tier fallback (pinned host -> pageable CPU, lines 530-537).
- 6. `PagedKvCache::mu_` mutex around metadata operations.
- 7. Per-layer K/V handles & GGML tensors at init.
- 8. H2D/D2H only on tier migration; GPU slab reads scatter across full span.
- 9. Exact; pads GPU FA slabs to 256 rows for `gqa_opt` (comment `zwaan_qwen2_create.cpp:268-270`).
- 10. Required because GGML `1579b02` (unpatched on CUDA & local Z6–Z7; CPU CI/release + `scripts/build_backend.sh:162` apply only `pr33386` Q4_0 repack) lacks native indirect block-table `flash_attn_ext` kernel.
- 11. True block-table paged FlashAttention kernel (isolated research branch / upstream GGML PR; detailed in `03-dead-code-and-consolidation.md` §3 `CROSS-REF-30-BLKTBL`).

#### ALG-15 — Paged KV Dense `KQ_mask` Fill (No Decode Delta Reuse) · `REPLACE_CANDIDATE`
- **Source:** `engine/src/zwaan_qwen2_eval.cpp:564-668` `[VERIFIED-SRC]`
- 1. $O(N_{\text{tokens}} \cdot n_{\text{kv}})$ dense `-INF` fill + $O(N_{\text{tokens}} \cdot B_{\text{active}})$ `memset` zero-runs **on every eval call** (delta reuse lines 645-649 applies only to `!cfg_.paged_kv && !use_ring`).
- 2. Hot path (every decode token + prefill chunk) `[ESTIMATED]`: at `n_kv=16384`, F16 mask = 32 KiB/tok CPU fill + H2D DMA; at `n_kv=65536`, 128 KiB/tok F16 (256 KiB F32 non-FA); at prefill `n_tokens=512, n_kv=8192`, 8 MiB F16 (16 MiB F32)!
- 3. $O(N_{\text{tokens}} \cdot n_{\text{kv}})$ pinned host buf + GPU `KQ_mask` tensor (+ duplicate `KQ_mask_swa` for SWA models, lines 669-670).
- 4. Sequential fill (`std::fill_n`) + coalesced `memset` runs (good).
- 5. Coalescing run loop predictable for contiguous blocks, branchy under fragmented slots.
- 6. `pkv_` slot lookup per unique `seq_id` cached in `pkv_slot_cache_`.
- 7. Zero steady-state alloc after `buf.ensure_bytes` warms; `pkv_slot_cache_` grows once to `n_seq_max`.
- 8. CPU -> pinned RAM -> PCIe H2D **every step** even when only 1 KV position changed!
- 9. Exact for FA; note `CROSS-REF-FA-OFF` (`Z77-FAOFF-01`, max_abs=0.4457 `[MEASURED-REF]`) on non-FA masked-hole reduction drift.
- 10. Driven by dense `KQ_mask` input requirement of GGML `flash_attn_ext` / `mul_mat`.
- 11. Extend per-sequence single-token delta update to paged KV (write only new `phys_slot=0` if slab unchanged), or eliminate mask via block-table paged attention kernel.

#### ALG-16 — Paged KV Tail-First Compaction · `NEEDS_MEASUREMENT`
- **Source:** `engine/src/zwaan_paged_kv_compact.cpp:96-184` `[VERIFIED-SRC]`
- 1. $O(S + B \log B + M \cdot L \cdot b_{\text{blk}})$ (scan free slots + collect/sort movable descending + copy $M$ blocks).
- 2. Maintenance / fragmentation trigger `[ESTIMATED]`: stalls entire `PagedKvCache` mutex during synchronous block copy + optional checksum recompute.
- 3. Temporary `free_slots` & `movable` `std::vector<uint32_t>`.
- 4. Good per-block layer copy; poor if `blocks_` sparse.
- 5. Early break when `dst_slot >= src_slot`.
- 6. Holds `mu_` across synchronous `copy_all_layers_locked(..., async_transfer=false)` (lines 102, 154)!
- 7. Two vectors + optional `std::string cerr` on failure.
- 8. Intra-tier VRAM D2D or DRAM memcpy per moved block × all KV layers (plus checksum readback if enabled).
- 9. Exact lossless relink; preserves `(id, generation)` handles and checksum-verifies before freeing source.
- 10. Assumes synchronous backend copy; GPU D2D bandwidth ~192 GB/s nominal on RTX 3050 Ti.
- 11. True block-table attention removes compaction need entirely; short-term, release `mu_` around pinned copy with `Migrating` state flag.

#### ALG-17 — Paged KV Tier Migration & Eviction/Demotion · `SIMPLIFY`
- **Source:** `engine/src/zwaan_paged_kv_share.cpp:551-586`; `zwaan_paged_kv_migrate.cpp:44-144,717-776` `[VERIFIED-SRC]`
- 1. `evict_or_demote_for_tier_locked`: $O(B)$ linear scan over all `blocks_` (line 561) picking `(pri, last_access_tick)`.
- 2. On tier exhaustion `[ESTIMATED]`: linear scan trivial for $B<4096$, PCIe D2H/H2D dominates migration (at ~3.1 GB/s PCIe Gen3 x4, 16 MiB KV block ~5.2 ms).
- 3. $O(1)$ metadata overhead per migration.
- 4. Sequential scan over `blocks_` array.
- 5. 3-tier priority branch (`SharedImmutable ref=0` -> `SharedImmutable` -> active).
- 6. Holds `PagedKvCache::mu_`; synchronous demote (`async=false`, line 576).
- 7. None in steady path (`err_out` only on error).
- 8. GPU VRAM <-> Host pinned/pageable RAM over PCIe.
- 9. Exact lossless block-by-block copy.
- 10. Dual-tier GPU + Host slab.
- 11. Maintain intrusive LRU/min-heap per `(tier, pri)` for $O(\log B)$ eviction + batch demotion over async DMA stream.

#### ALG-18 — Paged KV Prefix Fork & `attach_cached_prefix` · `REPLACE_CANDIDATE`
- **Source:** `engine/src/zwaan_paged_kv_share.cpp:453-543` `[VERIFIED-SRC]`
- 1. **$O(B^2 \cdot \text{block\_size})$**! Loop over `lb=0..B-1` copies `tokens[0 .. b_start+n_valid]` (line 496) and hashes the full prefix from scratch (line 498)! Plus $O(L \cdot b_{\text{blk}})$ checksum verification on hit if enabled.
- 2. Prefill admission `[ESTIMATED]`: at `N=2048, bs=16` ($B=128$), re-copies/re-hashes ~132K tokens; at `N=32768` ($B=2048$), ~33.6M token copies (~50–150 ms pure CPU waste before prefill even starts)!
- 3. $O(N)$ transient `query.token_ids` per block + `matched` handle vector.
- 4. Degrades to L2/L3 once prefix exceeds 32 KiB.
- 5. Hash-bucket collision chain + tenant `isolation_domain` empty guard (line 469).
- 6. Holds `PagedKvCache::mu_` for entire loop + optional checksum reads.
- 7. Fresh `PrefixIdentity` + `std::vector<int32_t>` re-assigned **every block** inside loop (lines 482, 496)!
- 8. DRAM only (plus optional VRAM readback if checksum enabled on GPU block!).
- 9. Exact full-identity match (model/tokenizer/rope/dtype/adapter/compat_digest/isolation_domain).
- 10. CPU; scales poorly to 32K–64K `#39` target!
- 11. Chained rolling hash `h[lb] = hash(h[lb-1], block_tokens[lb])` + parent block ID pointer -> **$O(N)$** time, zero quadratic token copy!

### C. MoE Execution, Expert Cache & PLE Storage

#### ALG-19 — MoE Split Decode Execution & Fused Hit/Shared Subgraphs · `KEEP`
- **Source:** `engine/src/zwaan_moe_split_exec.cpp:140-395,594-760` `[VERIFIED-SRC]`
- 1. Per layer: $O(k)$ cache partition + 1 GPU branch graph (`shared_ffn + hit_experts`) overlapped with CPU miss experts + 1 fused `post_moe[il]+pre_moe[il+1]` graph.
- 2. Hot path `[MEASURED-REF]`: Z6 Gemma-4-26B baseline 32.97–33.34 span tok/s (~30.2 ms/tok), warm 33.93–34.42 tok/s (`ec=lfu, ec_cap=400`).
- 3. Persistent `io_buf_` + `pre_moe_galloc_` + `static_gpu_galloc_` + coalesced packets (`[moe_in|topk|weights]`, `[hit_slots|hit_weights]`).
- 4. Good: pre-built static subgraphs, zero per-step graph allocation!
- 5. `pmode` 3-way branch (`hit==0`, `miss==0`, `both`, line 722) + `n_hit` index table.
- 6. **1 `ggml_backend_synchronize(gpu_backend_)` per layer** (line 602, 731) + `ggml_gallocr_alloc_graph` re-check every layer; `ExpertCache` refcount release + atomic observe per layer.
- 7. Zero steady-state heap allocs in loop (fixed pre-allocated host/GPU buffers).
- 8. Per layer: small coalesced D2H (`moe_in+topk+weights`), H2D (`hit_slots+hit_weights`), optional H2D (`miss_sum`) over PCIe.
- 9. Exact (equivalent to monolithic MoE graph modulo FP reduction order).
- 10. Exploits asymmetric PCIe Gen3 x4 + 4 GB VRAM + multi-core DDR4; uses persistent CUDA/GGML graphs.
- 11. Speculative/async multi-layer launch when `n_miss == 0` (avoiding host sync barrier on all-hit layers); CUDA Graph bucketization (`#34`).

#### ALG-20 — MoE Split Prefill Execution (Per-Layer Graph Rebuild) · `REPLACE_CANDIDATE`
- **Source:** `engine/src/zwaan_moe_split_prefill.cpp:450-700` `[VERIFIED-SRC]`
- 1. Per layer: $O(N_{\text{tok}} \cdot k)$ routing partition + **fresh `ggml_init` + graph build + `ggml_backend_buft_alloc_buffer` + `free`** (lines 509-527, 665-688).
- 2. Prefill hot path `[ESTIMATED]`: significant CPU/CUDA-driver overhead (buffer alloc/free + graph build + sync **per layer**).
- 3. Allocates/frees GPU `gpu_tmp` buffer + `std::vector`s (`hit_tok`, `hit_slot`, `miss_tok`, `miss_eid`, `hit_w`, `miss_w`, `hS` of size `n_hits * n_tokens`) every layer!
- 4. Scatter `hS` dense matrix (`n_hits * n_tokens` floats, line 689) is mostly zeros (90%+ sparse!).
- 5. Dynamic `all_res_hint` & `n_hits/n_misses` branches.
- 6. Multiple syncs per layer (`ggml_backend_synchronize` line 524 + blocking `ggml_backend_tensor_get` lines 635, 693-695).
- 7. Heavy per-layer heap + CUDA allocator churn (7+ `std::vector`s + `ggml_context` + `gpu_tmp` per layer × 30–48 layers).
- 8. H2D `moe_in`/mask/slots/dense `hS`, D2H `topk`/`weights`/`moe_in` **every layer**.
- 9. Exact; falls back to monolithic if `!kv_mutated && !aborted` (line 491).
- 10. High sensitivity to CUDA allocator latency (`cuMemAlloc`/VMM) and PCIe latency.
- 11. Pre-allocate persistent scratch `gpu_tmp` + reusable host vectors sized for `ubatch * k`; replace dense `[n_hits, n_tokens]` matrix with sparse scatter-add (`ggml_set_rows`/indexed add) or reuse P3 streamer (ALG-22).

#### ALG-21 — MoE Split Hybrid Executor (Recurrent / QSA / PLE) · `EXPERIMENTAL`
- **Source:** `engine/src/zwaan_moe_split_hybrid.cpp:210-310,528-858`; `zwaan_moe_split_hybrid_graphs.cpp:127-282` `[VERIFIED-SRC]`
- 1. Per token per layer: $O(k)$ partition + recurrent state update + optional QSA sparse indexer + PLE row gather/dequant + split MoE.
- 2. Hot path for hybrid MoE (e.g. Qwen3.5/Gemma4-like) `[ESTIMATED]`: adds PLE host gather + F32 dequant + H2D staging (`lines 741-750`) + `std::memcpy` bounces (`lines 834-841`).
- 3. Staging buffers + `ple_raw_host_` + `ple_f32_host_` + per-layer QSA kpool slabs.
- 4. Moderate; PLE random row gathers miss L3 unless cached.
- 5. Feature-gated (`qsa_active_`, `ple_storage_active_`, `is_gemma4_moe_`).
- 6. Per-layer sync + `drain_ple` synchronization (line 600).
- 7. Minor per-step `std::string perr` on error paths + `off_hp` during staging init.
- 8. Host PLE/RAM -> pinned F32 -> H2D; CPU/GPU MoE bounce via `memcpy`.
- 9. Experimental coverage; recurrent rollback requires verified checkpointing (`preemption.rs:98`).
- 10. Requires CUDA/CPU heterogeneous setup and verified hybrid arch descriptor.
- 11. Fuse quantized PLE upload (avoid CPU F32 dequant when backend supports `ggml_cast`); share common split-exec kernel harness with ALG-19.

#### ALG-22 — Double-Buffered P3 Layer-Major MoE Streamer · `KEEP`
- **Source:** `engine/src/zwaan_moe_streamer.cpp:55-85,208-549` `[VERIFIED-SRC]`
- 1. $O(L)$ layer ring pipeline (`ring_slots=2` default, `zwaan_qwen2_runner.h:89`) overlapping layer `i+1` H2D DMA with layer `i` GPU compute.
- 2. Prefill hot path `[ESTIMATED]`: saturates PCIe Gen3 x4 (~3.1 GB/s) when layers exceed VRAM; `check_swap_pressure` prevents OOM thrash.
- 3. `2 * max_layer_expert_bytes` VRAM ring + `2 * max_layer_expert_bytes` pinned host stage.
- 4. Sequential bulk copy per layer (optimal DMA burst).
- 5. Free-slot wait + cancellation/swap-pressure guards.
- 6. Fine-grained `xfer_done` and `compute_done` backend events (lines 57-72) — zero global device sync.
- 7. Ring allocated once at init; zero per-layer heap alloc.
- 8. Disk/DRAM -> `host_stage_buf` (CPU `memcpy` bounce) -> PCIe async H2D -> VRAM ring slot.
- 9. Exact.
- 10. PCIe Gen3/4 discrete GPU; disabled/unnecessary when `all_fit` VRAM or on UMA.
- 11. Register existing anonymous/repacked buffers (`cudaHostRegister`) to drop the extra CPU `memcpy` bounce into `host_stage_buf`.

#### ALG-23 — Expert Cache (`Static` Pinning & Decayed `Lfu` + Async Promoter) · `SIMPLIFY`
- **Source:** `engine/include_internal/zwaan_expert_cache.h:14,37-41,294-308`; `engine/src/zwaan_expert_cache.cpp:346-735`; `engine/src/zwaan_expert_cache_lfu.cpp:23-283,400-578` `[VERIFIED-SRC]`
- *(Note: Dynamic LRU is explicitly NOT implemented — header line 14 rejects dynamic LRU on PCIe Gen3 x4.)*
- 1. Lookup: $O(1)$ flat atomic array `lookup_[layer * n_experts + eid]`. **Decay (`begin_decode_step`, `_lfu.cpp:129-135`): $O(L \cdot E)$ eager float scan EVERY token!** **Victim scan (`maybe_schedule_lfu_promo`, `_lfu.cpp:194-211`): $O(\text{capacity})$ linear scan!**
- 2. Hot path (`ec=lfu, ec_cap=400` in Z6 `[MEASURED-REF]`): lookup ~10 ns; eager decay over 30×128=3840 floats (~15 KiB) ~1–3 µs (grows to ~20–40 µs on 48×512 models); victim scan over 400 slots ~1 µs; background DMA promotion ~1–3 ms off-thread on PCIe Gen3 x4.
- 3. `capacity * expert_bytes` GPU arena + `lookup_[L*E]` atomics + `lfu_scores_[L*E]` floats + 1 pinned stage slot.
- 4. Lookup/decay sequential & L1/L2 resident for small `L*E`; victim scan chases `slots_[si]` then random `lfu_scores_[s.layer * E + s.expert_id]`.
- 5. Lock-free CAS state machine (`Free -> Promoting -> Ready <-> InUse -> Evicting`).
- 6. Decode thread: atomic acq/rel + `promo_mu_` only when queueing a promo (max 2/tok). Promoter thread: `xfer_backend_` + `event_synchronize` off critical path. `resize_slots` does full global sync on both backends (`_lfu.cpp:507-510`).
- 7. Zero alloc on hot lookup/decay/observe; `SavedExpert` vector only in `resize_slots`.
- 8. DRAM -> pinned stage -> PCIe async H2D (background promoter).
- 9. Exact weights; approximate frequency ranking (`lfu_decay=0.995`, `hysteresis=1.15`, `min_admit=1.5`, `cooldown=8`).
- 10. Assumes PCIe bandwidth bounded; `ARGETRC\0` static profile warm-start optional.
- 11. **Lazy exponential decay** (`score = stored * decay^(step - last_step)` on access, dropping $O(L \cdot E)$ per-token scan to $O(k)$!) + sampled-K victim tournament (e.g., 16 random slots) instead of full $O(\text{capacity})$ scan; evaluate Basalt decayed-frequency (`#29`).

#### ALG-24 — Dynamic `op_offload` Cost Model Switching · `NEEDS_MEASUREMENT`
- **Source:** `engine/src/zwaan_qwen2_eval.cpp:239-290` `[VERIFIED-SRC]`
- 1. $O(1)$ analytical cost decision (`estimate_op_offload`).
- 2. Hot/prefill entry `[ESTIMATED]`: calls `ggml_backend_dev_memory` (CUDA driver query!) **every eval step** when `op_offload_mode == Auto`; on flip, calls `recreate_sched()` (expensive scheduler rebuild!).
- 3. $O(1)$ input struct; scheduler rebuild reallocates backend buffers.
- 4. Scalar register math.
- 5. Guarded by `!(n_tokens > 1 && ec_all_fit)` and `!qsa_active_`.
- 6. Implicit CUDA query lock inside `ggml_backend_dev_memory`.
- 7. None unless `recreate_sched` triggers.
- 8. Query only; scheduler flip changes future H2D/compute placement.
- 9. Analytical model uses startup `hw_prof_` snapshots (no runtime drift update).
- 10. Discrete GPU with free VRAM above `vram_reserve_bytes`.
- 11. Cache free-VRAM query with hysteresis/cooldown (don't call `ggml_backend_dev_memory` every decode token).

#### ALG-25 — PLE Open-Addressing Hash Table + Backward-Shift Clock & Async Prefetch · `KEEP`
- **Source:** `engine/src/zwaan_ple_storage.cpp:44-83,214-363,543-725` `[VERIFIED-SRC]`
- 1. Lookup/insert/erase: $O(1)$ avg (power-of-2 linear probing, **backward-shift deletion**, ZERO tombstones, line 316!). Batch gather: $O(N_{\text{rows}})$ with miss deduplication.
- 2. Hot path on PLE models `[ESTIMATED]`: sub-µs hits; misses coalesce into ALG-26 positional I/O; optional background prefetch thread overlaps next batch.
- 3. `arena_` capped to `[min_cache_bytes, max_cache_bytes]` + power-of-2 `hash_table_` (`>=2× cap_rows`, line 71) + `ref_bits_` clock vector.
- 4. Excellent open-addressing cache locality (`mix_row_id` Fibonacci/splitmix hash).
- 5. Predictable fast-hit path; tombstone-free erase simplifies probing.
- 6. Dedicated mutex + condvar for async prefetch thread (`pf_thread_`).
- 7. `miss_first_pos` `std::unordered_map<uint64_t, size_t>` per `gather_batch` (line 610)! *(minor improvement target)*
- 8. SSD (via ALG-26) -> `arena_` -> `out_buf` `memcpy`.
- 9. Exact raw row bytes; dedup copies hit/fetched rows via `dst_pos/src_pos` `memcpy` (line 666).
- 10. Handles NVMe/SATA/mmap fallback; `ZWAAN_PLE_CONT=1` historical note in Z7.0.
- 11. Reuse pre-allocated scratch map for `miss_first_pos` to eliminate per-batch hash-map heap churn.

#### ALG-26 — PLE Multi-Threaded Sorted Coalesced Positional I/O · `KEEP`
- **Source:** `engine/src/zwaan_ple_io.cpp:39-140` `[VERIFIED-SRC]`
- 1. $O(M \log M)$ request sort + $O(M)$ page-aligned coalescing into `CoalescedGroup` (capped `kMaxDirectChunkBytes = 1 MiB`, line 45) + parallel execution across `clamp(phys*2, 2, 8)` persistent workers.
- 2. Hot path on PLE misses `[ESTIMATED]`: avoids per-token thread spawn; maximizes NVMe/SATA queue depth & eliminates duplicate same-page reads.
- 3. Persistent `WorkerScratch[]` (aligned `O_DIRECT` buffers, up to 1 MiB/worker).
- 4. Sorted physical offsets improve SSD read-ahead and reduce seek/queue amplification.
- 5. Fast single-request buffered path vs coalesced/`O_DIRECT` path (line 123).
- 6. Persistent worker pool (`mu`, `cv_work`, `cv_done` + atomic `next_group` work-stealing).
- 7. Zero per-token thread creation; reuses `WorkerScratch`.
- 8. SSD -> (optional aligned scratch) -> caller `dst`; optional interior-page cache drop.
- 9. Exact positional reads (`read_exact_pos`).
- 10. Portable POSIX `pread` / `O_DIRECT` + Win32 fallback; zero mandatory `liburing` dep (line 3).
- 11. Optional Linux `io_uring` backend behind build flag if NVMe random-IOPS ceiling becomes bottleneck.

### D. CPU Runtime, Tokenization & Sampling

#### ALG-27 — Persistent Per-Context GGML CPU Thread Pool (`poll=5` / Adaptive `poll=0`) · `NEEDS_MEASUREMENT`
- **Source:** `engine/include_internal/zwaan_cpu_threadpool.h:28-100`; `engine/src/zwaan_qwen2_eval.cpp:231-232` `[VERIFIED-SRC]`
- 1. Barrier spin-poll (`poll=5` default, adaptive `poll=0` when `n >= logical_cores`, lines 55-57); `O(n_threads)` wake/join per GGML compute node.
- 2. Hot path (every CPU op) `[MEASURED-REF]`: PR #98 eliminated per-eval spawn/teardown; `#33` Z6.7 follow-ups still open (`phys < n < logical` SMT cap, flat/non-SMT `poll=0` vs `poll=5`, `workers[0]` affinity, cache-line separation).
- 3. `O(n_threads)` OS thread stacks (persistent per context; `paused=true` at idle -> 0% CPU, line 12).
- 4. Risk of false sharing across barrier/polling vars in upstream `ggml-cpu` (`#33`).
- 5. Spin-then-yield/condvar backoff depends on `poll`.
- 6. High sensitivity to barrier sync latency across hybrid P/E cores or SMT siblings (`strict_cpu=false`).
- 7. Zero per-token alloc (threads created once per context).
- 8. Cross-core L2/L3 cacheline ping-pong on small MoE/RMSNorm reductions.
- 9. Exact.
- 10. Dynamically resolves GGML threadpool symbols via `ggml_backend_reg_get_proc_address` (zero `libgomp`, works under `GGML_BACKEND_DL=ON`); Windows Group-0 `id >= 64` skip (line 68); macOS affinity no-op.
- 11. Measure `poll=0..10` and SMT-aware thread cap across Intel hybrid / AMD Zen / Apple Silicon (`#33`).

#### ALG-28 — Execution-Verified CPU ISA Probe (`SIGILL` / MSVC SEH) · `KEEP`
- **Source:** `engine/src/zwaan_cpu_isa.cpp:51-77,436-488` `[VERIFIED-SRC]`
- 1. $O(1)$ per instruction-set test, executed once via `std::call_once` (line 480).
- 2. Startup only `[ESTIMATED]`: <1 ms; caches result forever.
- 3. $O(1)$ static `CpuIsaProbeResult`.
- 4. N/A (few CPUID + probe instructions).
- 5. Platform guards: POSIX `sigaction`/`sigsetjmp`, MSVC `__try/__except`, MinGW fail-closed `false`, TSan fail-closed `false` (line 438-453).
- 6. `std::call_once` + `g_sigill_mu` (single-shot).
- 7. Zero heap alloc.
- 8. None.
- 9. Exact hardware verification (catches OS/hypervisor XSAVE masking bugs that naive CPUID misses).
- 10. x86_64/i386/ARM64; note MinGW returns `false` (no SEH).
- 11. On MinGW, consider Vectored Exception Handler (`AddVectoredExceptionHandler`) if MinGW builds ever ship.

#### ALG-29 — P-Core Affinity Pinning & Sysfs Package Temp Poll · `SIMPLIFY`
- **Source:** `engine/include_internal/zwaan_platform.h:780-861`; `engine/src/zwaan_qwen2_eval.cpp:220-236` `[VERIFIED-SRC]`
- 1. Affinity: $O(\text{logical\_cores})$ bitmask setup once per context (`decode_affinity_done_`). **Temp poll: `opendir("/sys/class/hwmon")` + `readdir` + file opens every 32 decode tokens!**
- 2. Hot path (1× per 32 decode tokens) `[ESTIMATED]`: ~50–200 µs spike per sysfs directory enumeration every ~1 s (33 tok/s).
- 3. Stack `cpu_set_t` / temp `std::string`s per directory entry.
- 4. Kernel sysfs traversal (poor, dentry/virtual FS overhead).
- 5. Hysteresis `>=92°C` throttle / `<80°C` release (`zwaan_qwen2_eval.cpp:224-225`).
- 6. None.
- 7. Repeated `std::string` + `std::ifstream` allocations inside `cpu_package_temp_c()` (lines 818-855).
- 8. Syscalls to `/sys/class/hwmon` or `/sys/class/thermal`.
- 9. Exact Linux temp; returns `-1.0` on Windows/macOS (no thermal throttle there!).
- 10. Linux sysfs only; Windows affinity capped at 64 CPUs (Group 0, line 799); macOS no-op (line 807).
- 11. **Cache resolved hwmon file path once at startup** and keep/re-`pread` fd (zero `opendir`/allocs per poll); evaluate Windows PDH/WMI or GPU thermal feedback.

#### ALG-30 — BPE Tokenizer (`priority_queue` + `std::list` Special Split + Unicode Tables) · `SIMPLIFY`
- **Source:** `engine/src/zwaan_tokenizer.cpp:333-664`; `engine/src/zwaan_unicode_tables.h:42-80` `[VERIFIED-SRC]`
- 1. BPE merge per word: $O(M \log M)$ heap-based (`priority_queue`, line 540). **Special-token split: $O(S_{\text{special}} \cdot L)$** nested `std::list<Frag>` × `find(needle)` scan (lines 636-664)! Unicode range check: binary/linear table lookup.
- 2. Prompt/prefill `[ESTIMATED]`: fast for typical prompts; degrades severely on long 32K–64K prompts with hundreds of special/added tokens (e.g. Gemma/Qwen2/ChatML).
- 3. $O(|V|)$ `token_to_id_` + `merge_ranks_` maps + per-word `syms` + `std::list` fragments.
- 4. Poor: `std::list<Frag>` node chasing, per-symbol heap `std::string`s, `unordered_map` lookups on concatenated `key_buf`.
- 5. Stale-pair lazy skipping in PQ (lines 563-567); GPT-2 vs raw SPM byte fallback (line 586).
- 6. Read-only post-`load()`; zero locks.
- 7. High: one `std::string` per initial codepoint/byte (`lines 513,522`), `std::list` nodes, `substr` copies (lines 655, 662), plus fallback `decode_utf8_with_offsets` (lines 598-600).
- 8. DRAM only.
- 9. Exact parity with GPT-2/Qwen2/SentencePiece-BPE pretokenizers & longest-first special tokens.
- 10. CPU only; compiled static Unicode range tables.
- 11. Replace `std::list` special-token splitter with **Aho-Corasick / prefix trie** ($O(L + \text{matches})$); store `(offset, len)` slices into `raw_word` + `string_view` merge keys to cut per-byte `std::string` allocs.

#### ALG-31 — Logits Sampling & Stop-Sequence Holdback · `SIMPLIFY`
- **Source:** `engine/src/zwaan_sampling.cpp:17-402` `[VERIFIED-SRC]`
- 1. Greedy: $O(|V|)$ scan (+ $O(R \log R)$ penalty sort). Stochastic: $O(|V| + K_{\text{cand}} \log k)$ (`partial_sort` when `top_k < |V|`, else full `sort`, lines 345-352). Stop-seq: $O(S_{\text{stops}} \cdot L_{\text{pending}})$.
- 2. Hot path (every decoded token) `[ESTIMATED]`: on 262K vocab (Gemma-4), full CPU `float` scan = 1.05 MiB/tok (~0.1–0.3 ms greedy; 1–4 ms stochastic if `top_k=0` sorts all 262K!). Note GPU greedy argmax shortcut exists in `zwaan_qwen2_eval.cpp:709-716` (transfers 8 B only!).
- 3. `scratch` vector $O(|V|)$ + per-call `counts` map, `sorted_counts`, `probs(k)` doubles (`8 * k` B).
- 4. Linear scan over logits (good); `std::unordered_map<int32_t,int32_t>` (line 258) scatters.
- 5. NaN/`+Inf` fail-closed guards on every logit (lines 288-295, 319-325).
- 6. None (per-sequence state).
- 7. **Hot-path allocs inside `sample_logits`:** `counts` hash map (line 258), `sorted_counts` vector (line 252), `probs(k)` vector (line 358); `push_bytes` allocates temporary `std::string(data, len)` (line 162).
- 8. Full logits D2H (1.05 MiB for 262K vocab) unless GPU greedy argmax fast path engaged.
- 9. Exact deterministic lowest-ID tie-break + `double` softmax precision; clamps `scaled < -700.0`.
- 10. Scalar CPU; GPU argmax only for greedy without penalties.
- 11. Reuse caller scratch buffers for `counts`/`sorted_counts`/`probs`; use `nth_element` before sorting `top_k` or GPU top-k/softmax reduction kernel for large vocabs (262K) when `top_k <= 64`.

### E. Control Plane, Scheduler, Telemetry & HTTP Serving

#### ALG-32 — Scheduler Adaptive Policy Derivation & Lock-Free Seqlock · `KEEP`
- **Source:** `rust/crates/zwaan-core/src/scheduler/policy.rs:150-246,350-411` `[VERIFIED-SRC]`
- 1. Policy derivation: $O(1)$; seqlock `snapshot()` read: $O(1)$ wait-free/retry-loop over 6 atomics.
- 2. Hot path (`allows_admission` / `snapshot` on scheduler tick) `[ESTIMATED]`: ~10–30 ns lock-free read.
- 3. $O(1)$ (~64 B cacheline-sized atomic struct).
- 4. High locality (single small struct).
- 5. Rare retry if concurrent writer holds odd seq (`spin_loop()`, line 199).
- 6. Zero locks on reader path; `Acquire`/`Release` + `fence(Acquire)` ordering (lines 197, 208). *(Verify single-writer invariant at caller.)*
- 7. Zero alloc on `snapshot()`/`update()`.
- 8. DRAM/L1 coherence only.
- 9. Exact; clamps headroom `i128 -> i64` avoiding overflow; UMA explicitly zeroes discrete VRAM headroom (lines 177-181).
- 10. Standard Rust atomics (`Ordering::Acquire/Release/Relaxed`).
- 11. Keep as-is; optionally align seqlock fields `#[repr(align(64))]` to avoid false sharing with adjacent scheduler state.

#### ALG-33 — Scheduler Preemption Victim Selection · `KEEP`
- **Source:** `rust/crates/zwaan-core/src/scheduler/preemption.rs:68-140` `[VERIFIED-SRC]`
- 1. $O(Q)$ single linear pass over active requests ($Q \le 64$).
- 2. Pressure/admission-conflict path `[ESTIMATED]`: <1 µs.
- 3. $O(1)$ stack state (zero heap allocation, doc line 81).
- 4. Linear slice scan.
- 5. Fail-closed refusal on hybrid-recurrent without verified checkpoint (line 98).
- 6. Caller holds scheduler state.
- 7. Zero heap alloc.
- 8. None.
- 9. Exact deterministic 5-tuple total order `(priority, preemption_count, -remaining, -arrival_seq, -req_id)`.
- 10. Platform-independent Rust.
- 11. None needed; clean minimal design.

#### ALG-34 — Radix Prefix Cache Trie & Tenant Isolation · `SIMPLIFY`
- **Source:** `rust/crates/zwaan-core/src/scheduler/prefix_cache/{trie.rs:33-160,mod.rs:127-257,590-665}` `[VERIFIED-SRC]`
- 1. Lookup/insert: $O(N_{\text{tok}})$ path traversal (+ edge split); **Eviction (`ensure_capacity`, `mod.rs:631-663`): $O(K_{\text{evict}} \cdot E)$** (recomputes `current_blocks()` summing all entries AND scans `entries.values().min_by_key(...)` on every loop iteration!).
- 2. Prefill admission `[ESTIMATED]`: fast for $E \le 64$, quadratic churn at high entry counts.
- 3. $O(\text{unique prefix tokens})$ across `HashMap<u64, TrieNode>` + `HashMap<u64, Entry>`.
- 4. Moderate/poor: nested `HashMap`s + `Vec<u64>` bucket clone **every hop** in `insert_path` (`trie.rs:142-146`).
- 5. Tenant `isolation_domain` empty guard fails closed (`mod.rs:257,440`).
- 6. Single-threaded ownership inside scheduler worker.
- 7. `bucket.cloned()` in `insert_path` (`trie.rs:145`), `Vec<SeqSlot>` return allocs.
- 8. DRAM metadata only (triggers KV COW fork or eviction in native engine).
- 9. Exact token-ID match + FNV-1a compat key (`default_compat_hash`, `trie.rs:33-51`).
- 10. Pure Rust stdlib `HashMap`.
- 11. Borrow `children.get(&h)` without `.cloned()`; maintain running `total_blocks: usize` counter + `BTreeSet<(u64, u64)>` LRU index for $O(\log E)$ eviction.

#### ALG-35 — Closed-Loop 3-Band Hysteresis Controller & `SafetyFloorTracker` · `CONSOLIDATE`
- **Source:** `rust/crates/zwaan-core/src/adaptive_control/controller.rs:27-140,822-835`; `rust/crates/zwaan-core/src/safety_floor.rs:7-155` `[VERIFIED-SRC]`
- 1. $O(1)$ threshold comparison + ring-buffer append (`TransitionRing<RING_CAP>`).
- 2. Background control tick (~100–1000 ms) `[ESTIMATED]`: <10 µs CPU.
- 3. $O(\text{RING\_CAP})$ fixed const-generic array.
- 4. Dense stack/inline struct.
- 5. Asymmetric hysteresis: instant escalation, dwell + consecutive-healthy recovery (`5000ms`/`3000ms`, `5` samples).
- 6. Publishes snapshot into lock-free seqlock (ALG-32).
- 7. Zero steady-state alloc (const-generic ring).
- 8. Reads OS/GPU telemetry snapshots (ALG-37).
- 9. Thresholds **conflict** with C++ `zwaan_admission.h:147` (`PSI crit 35/15` vs `45/20`; reserve margin `+25%/+50%` vs `+75%`) — see `03-dead-code-and-consolidation.md` §2.13!
- 10. Linux PSI/swap/majflt native; Windows commit headroom; macOS Darwin pressure level.
- 11. Consolidate single versioned threshold table across Rust `controller.rs`, `safety_floor.rs`, `policy.rs`, and C++ `zwaan_admission.h`.

#### ALG-36 — Multi-Threaded L3-Exceeding DDR Bandwidth Sweep · `KEEP`
- **Source:** `rust/crates/zwaan-core/src/hw_discovery/bandwidth.rs:16-160` `[VERIFIED-SRC]`
- 1. $O(P_{\text{pts}} \cdot \text{passes} \cdot B_{\text{ws}})$ where $B_{\text{ws}} = \text{clamp}(16 \cdot L3, 64\text{ MiB}, 256\text{ MiB}) \le 12.5\%$ free RAM; 4-way unrolled `stream_sum_u64`.
- 2. Startup/CLI `--probe-ddr` only `[MEASURED-REF]`: resolves `i5-11300H` 1 thr `17.62–20.01` vs 4 thr `36.05` vs 8 thr `36.14–36.71 GB/s`; ~0.2–0.8 s total run.
- 3. Single `64–256 MiB` temporary buffer freed on return.
- 4. Pure sequential read streaming; deliberately exceeds L3 by 16× to measure DRAM not cache.
- 5. Zero branches inside 4-way chunk loop (`as_chunks::<4>`).
- 6. `Barrier::new(n_threads)` start/end sync inside `std::thread::scope`.
- 7. One buffer + thread handles per point.
- 8. DRAM -> CPU registers (read-only; misses write bandwidth / copy latency).
- 9. Median of 3 passes + spread %; optimal thread point = smallest `t` hitting `>=97%` peak (line 20).
- 10. Portable Rust; compiler auto-vectorizes `u64` sum (consider SIMD/AVX2 check on MSVC if scalar).
- 11. Complement with a bounded active **PCIe H2D/D2H probe** (`#29` missing gap) and optional read+write Triad arm if write bandwidth matters.

#### ALG-37 — GPU/OS Telemetry & Discovery Probes (NVML / sysfs / `nvidia-smi`) · `CONSOLIDATE`
- **Source:** `rust/crates/zwaan-core/src/telemetry/gpu.rs:403-530`; `hw_discovery/gpu.rs:233-291,551-613`; `hw_discovery/providers.rs:21,366-384,680` `[VERIFIED-SRC]`
- 1. $O(D_{\text{PCI}})$ sysfs scan + dynamic `libnvidia-ml.so.1` `nvmlInit_v2`/`nvmlShutdown` **per poll** + fallback `nvidia-smi` subprocess.
- 2. Startup + periodic poll `[ESTIMATED]`: **called TWICE per `collect_gpu_telemetry_with_paths`** (`discover_gpus_with_paths` line 413 calls NVML internally at `hw_discovery/gpu.rs:291`, then `telemetry/gpu.rs:432` calls `query_nvml_by_bus_ids` again!). `nvmlInit_v2` adds ~20–80 ms per call; `nvidia-smi` fork/exec ~50–150 ms.
- 3. Small `BTreeMap`/`Vec` per call.
- 4. Virtual FS + dynamic linker symbol lookups.
- 5. D3cold `runtime_status == "suspended"` guard prevents waking sleeping dGPU (good!).
- 6. Global NVML library init/shutdown lock inside driver.
- 7. `Vec<String>` bus IDs, `GpuProfile`, `GpuDeviceMetrics` per poll.
- 8. PCIe config-space / driver IOCTL queries (zero GPU compute).
- 9. Exact; note known bug `#69`: `hw_discovery/mod.rs:640-642` checks only `WAYLAND_DISPLAY`/`DISPLAY` -> `desktop_session=false` on Windows.
- 10. Linux sysfs + NVML + amdgpu + Vulkan ICD; Windows `nvidia-smi` fallback; macOS separate module.
- 11. Reuse NVML results returned by `discover_gpus_with_paths` (cut double call in half!); cache dynamic `Library` handle while device active (respecting D3cold close policy).

#### ALG-38 — HTTP Bearer Constant-Time Auth, Body Limit & SSE Streaming · `KEEP`
- **Source:** `rust/crates/zwaand/src/{auth.rs:17-98,body_limit.rs:14-85,openai.rs:354-512,inprocess_http.rs:542-742}` `[VERIFIED-SRC]`
- 1. `constant_time_eq`: $O(\max(|a|,|b|))$ branchless `black_box` XOR fold. Body limit: $O(B_{\text{body}})$ buffered up to `4 MiB` (`DEFAULT_MAX_BODY_BYTES`, line 14). SSE relay: $O(1)$ per chunk over `mpsc::channel(64)`.
- 2. Per HTTP request / per streamed token `[ESTIMATED]`: auth <1 µs; SSE <20 µs/chunk (bounded backpressure + `CancelOnDropStream`).
- 3. Up to 4 MiB buffered request body per in-flight POST/PUT/PATCH; 64-slot SSE channel per stream.
- 4. Sequential buffer/channel access.
- 5. Fail-closed remote auth (`MIN_REMOTE_TOKEN_LEN = 16`, line 17).
- 6. `state.config.read().await` per request in `auth.rs:66`; async channel send per token.
- 7. Clones `host`, `api_token` (`auth.rs:67`) and `path.to_string()` (`body_limit.rs:43`) per request; allocates `Event` JSON string per SSE chunk.
- 8. Loopback/TCP socket <-> Rust `Bytes` <-> JSON parse.
- 9. Exact; constant-time comparison prevents timing side-channel.
- 10. Standard Axum/Tokio async runtime.
- 11. Micro-optimization only: use `Arc<str>` for config token/host and skip `path.to_string()` on normal requests (`<4 MiB`).

---

## 3. Cross-Cutting Priority Summary

- **Highest algorithmic win (scaling 2K–64K `#39`):** **ALG-18** (`attach_cached_prefix` $O(B^2 \cdot \text{bs})$ -> $O(N)$ chained hash), **ALG-15** (paged `KQ_mask` dense fill -> delta update or block-table kernel), **ALG-14** (true block-table paged attention vs slab padding).
- **Highest prefill/decode CPU+driver win:** **ALG-20** (per-layer prefill graph rebuild + `gpu_tmp` alloc/free + dense `hS`), **ALG-30** (`std::list` special-token split -> Aho-Corasick/trie), **ALG-23** (lazy LFU decay + sampled eviction), **ALG-31** (scratch-buffer reuse in `sample_logits`).
- **Highest control-plane consistency win:** **ALG-07/08/09** (single memory/planning model), **ALG-35** (reconcile `controller.rs` vs `zwaan_admission.h` thresholds), **ALG-37** (remove double NVML poll).
- **Key gaps vs partial implementations on `6c909ff7`:** Unified Rust+C++ PCIe H2D/D2H probe (`#29`: Rust lacks an active probe; C++ `zwaan_adaptive_exec.h:206-242` already has a pinned 16 MiB H2D-only probe), multi-shape CUDA Graph warmup/tuning (`#34`: `zwaan_qwen2_create.cpp:672-675` + `zwaan_qwen2_graph.cpp:152-177` already implement `256×64B` LRU `graph_meta_buf_` buckets), PGO/LTO (`#33`), and dynamic expert LRU (intentionally absent/rejected).
