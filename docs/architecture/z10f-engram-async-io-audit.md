# Z10-Final Section 4 — Strata Relic & General Engram / Async Memory I/O Audit

**Status:** Research & Design Only (Phase A; zero C++ edits) · **Base HEAD:** `107aad8482317eaddf8c14853ac3aa68a6bd69d6`
**Scope:** Independent audit of `KyokoTanaami/strata-relic` + design of a general, hardware-adaptive Engram/PLE and Async Memory I/O subsystem decoupled from the speculative execution controller (`docs/architecture/z10f-adaptive-speculative-design.md`).

> **Epistemic labels:** `[VERIFIED-REPO]` directly inspected in this worktree · `[VERIFIED-WEB-SUMMARY]` corroborated via `search_web` results (no direct raw HTTP fetch available in sandbox) · `[INACCESSIBLE]` raw upstream file not readable verbatim in this environment · `[INFERRED]` engineering deduction from verified facts.

---

## 1. Independent Verification of `KyokoTanaami/strata-relic`

### 1.1 Provenance, Scope & Accessibility Limits

- **Upstream repository:** `https://github.com/KyokoTanaami/strata-relic` — a public Windows CUDA fork/patchset (37-file patch) on top of Niko1221's **Strata** local LLM inference engine, targeting Qwen4-35B-A3B on 12 GB consumer GPUs (e.g., RTX 3060) paired with SATA SSD storage `[VERIFIED-WEB-SUMMARY]`.
- **Linux benchmark report:** `https://github.com/KyokoTanaami/strata-relic/blob/main/benchmarks/linux_rtx3060/SUMMARY.md` — PR #1 contributed by `muazkadan` validating Linux RTX 3060 12 GB behavior `[VERIFIED-WEB-SUMMARY]`.
- **What could NOT be read verbatim:** Direct HTTP/raw file reads are unavailable in the sandbox (`read_url_content` is not exposed). Therefore the exact `LICENSE` text, exact 37 patched filenames, full `SUMMARY.md` table rows/CSVs/SHA-256 checksums, exact `DFlash2` GGUF tensor/metadata keys, and exact `strata-relic` Engram header parser code remain **`[INACCESSIBLE]`**. No unverified numbers or code details are fabricated below.

### 1.2 License & Attribution Compatibility

| Artifact | License | Compatibility w/ Zwaan (`Apache-2.0`) | Notes |
| --- | --- | --- | --- |
| `KyokoTanaami/strata-relic` code/patch | `MIT` `[VERIFIED-WEB-SUMMARY]` | Compatible (notice required if any code copied) | Verbatim `LICENSE` file `[INACCESSIBLE]`; Zwaan takes a **clean-room** native design (zero patch copying planned). |
| Companion universal `DFlash2` weights | `Apache-2.0` `[VERIFIED-WEB-SUMMARY]` | Compatible (weights distributed separately) | Never bundled in Zwaan wheel/sdist; license applies per checkpoint owner. |
| `Qwen4-35B-A3B` / Unsloth `Q5_1` Engram | Upstream model terms `[INACCESSIBLE]` | User-fetched external asset | Verify exact HF model card before linking/mirroring. |

### 1.3 Technical Techniques Verified at Summary Level

- **Engram / PLE placement & RAM-head + SSD-tail:** Routes Unsloth's ~15.4 GB `Q5_1` Engram table to a SATA SSD using overlapped Windows **`FILE_FLAG_NO_BUFFERING`** direct I/O with **lock-safe ticket retirement**, freeing host RAM while retaining ~96% of max speed `[VERIFIED-WEB-SUMMARY]`. Adds commit-aware **`--ple-ram-heads auto`** checking Windows physical + page-file commit headroom and `VirtualLock` to avoid thrashing `[VERIFIED-WEB-SUMMARY]`.
- **Windows WDDM & numerical precision:** Adds WDDM memory-budget monitoring to reduce driver page demotions/evictions, and removes stock CUDA `--use_fast_math` in favor of strict `/fp:precise` with bit-exact AVX2 checks `[VERIFIED-WEB-SUMMARY]`.
- **DFlash2 (decoupled cross-ref):** Speculative block drafter (Apache-2.0 universal fine-tuned variant; indexed BF16 path-selector / copy-streak confirmation mentioned in summaries) `[VERIFIED-WEB-SUMMARY]`. Exact GGUF schema, two-tap conv tensor names, and drafter weights contract are `[INACCESSIBLE]` here and belong strictly in Section 3 (adaptive speculative RFC), **not** inside the Engram/I/O subsystem.
- **Expert residency & long-context techniques:** Exact internal expert-cache eviction, KV compaction, and attention-kernel changes inside the 37-file patch are `[INACCESSIBLE]`. Only the reported context sizes and headline speeds appear in public summaries.

### 1.4 Benchmark Methodology Audit (Non-Apples-to-Apples)

| Run | Hardware & OS | Model / Engram Quant | Context & Notes | Reported Headline |
| --- | --- | --- | --- | --- |
| Windows `strata-relic` `[VERIFIED-WEB-SUMMARY]` | RTX 3060 12 GB + SATA SSD, Windows 11 | ISTA-DASLab `IQ3_XXS` (~14.0 GB) + Unsloth `Q5_1` Engram (15.4 GB) | Speculative DFlash2 pooled decode; **real-filled `512K`** context (zero pad/reuse shortcuts reported) | ~`160.8 tok/s` pooled decode; **`78.4 tok/s`** at real-filled `512K` |
| Linux `SUMMARY.md` (PR #1, `muazkadan`) `[VERIFIED-WEB-SUMMARY]` | RTX 3060 12 GB, Linux | Heavier `Q6` Engram; Windows-specific RAM-head/WDDM/I/O opts off | `65K` context; file/code edit workload vs stock Strata `v0.2.44` | **`337.7 tok/s`** vs `180.5 tok/s` stock |

**Methodology caveats (mandatory):**
1. **Do NOT compare directly against Zwaan Wave 3B T4 (`15.3–16.3 tok/s`)**: different GPU (RTX 3060 12 GB vs T4 16 GB), different quant (`IQ3_XXS` vs `UD-Q4_K_M`), speculative drafter (DFlash2 pooled vs native decode without EC active), and different OS/workload.
2. Exact prompt lengths, batch sizes, repeat counts, warm/cold split, PPL/KL impact of `IQ3_XXS` + `Q5_1`, and RSS/swap deltas are `[INACCESSIBLE]` from search summaries alone.
3. No competitor-superiority claims or target-manipulation are derived from these figures; only the **architectural mechanisms** (RAM-head + SSD-tail, direct unbuffered overlapped I/O, ticket retirement, WDDM/commit awareness, external Engram table separation) inform Zwaan's design.

### 1.5 Engram / PLE Ecosystem Metadata Format (`llama.cpp` PR `#31185` & `deepseek41`)

Public GGUF specs (`[VERIFIED-WEB-SUMMARY]`, cross-checked against Zwaan's own `zwaan_arch_catalog_mla_next.cpp` `[VERIFIED-REPO]`):
- **Primary table tensor names:** `per_layer_token_embd.weight` (Qwen4-35B-A3B, Gemma-4-E4B, `deepseek41`) and `engram_embd.weight` (DeepSeek-V4.1 variants).
- **Standalone external file (`llama.cpp` PR `#31185`):** `--ple <path-to-engram.gguf>` separates the massive lookup table (11–41 GB on Qwen4, 110–196B params on DeepSeek-V4.1) from base model shards so users can swap table quants (`IQ4_NL` / `Q5_1` / `Q6` / `Q8_0`) independently `[VERIFIED-WEB-SUMMARY]`.
- **Standard metadata keys:** `{arch}.ple.ngram_size`, `{arch}.ple.heads_per_ngram`, `{arch}.ple.n_heads`, `{arch}.ple.head_dim`, `{arch}.ple.layers`, `{arch}.ple.layer_multipliers`, `{arch}.ple.head_offsets`, `{arch}.ple.head_vocab_sizes`, `{arch}.engram.pad_token_id`, `{arch}.engram.token_map` (`{arch}.engram.max_ngram_size` on some forks).

---

## 2. Audit of Zwaan's Existing PLE, Engram & Memory Stack (`[VERIFIED-REPO]`)

### 2.1 Existing Building Blocks & Line Counts

| Component | Path & LOC | Current Capability |
| --- | --- | --- |
| PLE residency & row cache | `engine/include_internal/zwaan_ple_storage.h` (`406L`), `engine/src/zwaan_ple_storage.cpp` (`839L`) | Dynamic `select_ple_residency_policy()`, immediate-admit CLOCK/LRU flat open-addressed table storing **raw quantized bytes** (backward-shift deletion, zero tombstones, zero 2-hit/TinyLFU cold penalty), deduplicated batch gather, single-thread `prefetch_async()`. |
| Portable sorted I/O | `engine/src/zwaan_ple_io_internal.h` (`106L`), `engine/src/zwaan_ple_io.cpp` (`442L`), `engine/src/zwaan_ple_io_platform.cpp` (`461L`) | Persistent worker pool (`clamp(phys*2, 2, 8)`), offset-sorted same-page coalescing, Linux `pread` + interior-page `POSIX_FADV_DONTNEED`, optional aligned `O_DIRECT`, macOS `F_NOCACHE`, Win32 `CreateFileW` + `FILE_FLAG_OVERLAPPED`, strict fail-closed short/EOF/error checks. |
| Deferred binding | `engine/src/zwaan_weight_loader.cpp:293-310` (`927L`) | `should_defer_ple_binding()` keeps `per_layer_token_embd.weight` unbound (header only) so `PleStorageTable` serves rows without mmap bloat. |
| W4 Engram metadata/eval | `engine/src/zwaan_arch_catalog_mla_next.cpp:138-155,461-475,682,751-760` (`782L`), `engine/src/zwaan_w4_state.cpp:481-544`, `engine/src/zwaan_w4_eval.cpp:132` | Parses full `deepseek41` / `hy_v4_flash` Engram metadata (`token_map`, `head_vocab_sizes`, `head_offsets`, `layer_multipliers`, `engram_pad_id`) and supports multi-layer `engram_idx` hashing. |
| Hybrid split overlap | `engine/src/zwaan_moe_split_hybrid.cpp:210-262,589-607` (`913L`) | Calls `prefetch_async_i32()` before `blk.0`, drains before `plan_.ple_layer_idx`, dequantizes to F32 host buf, uploads `io_ple_raw_` (`GGML_TYPE_F32`) to GPU. |
| Unified budget / pool / residency | `zwaan_admission.h:813-916` (`916L`), `zwaan_buffer_pool.h` (`228L`), `zwaan_residency.h` (`189L`), `zwaan_expert_cache.h` (`627L`) | 11-bucket `ZwaanResourceBudget` (discrete vs UMA), `ZwaanHostMemorySnapshot` (Linux PSI/cgroup/zram, Win32 commit limit, Darwin pressure), `ZwaanPressureHysteresis`, `ResidencyController` (4 physical domains), `ExpertCache` (being generalized to heterogeneous groups in Track 1 `89e1b613`, pending verification). |

### 2.2 Grounded Repo-Local Baseline (Z6.5, `docs/research/z10a/00-historical-reconstruction.md:114-115`)

- `Qwen4-35B-A3B` `per_layer_token_embd.weight` (`IQ4_NL`, `72 B/row`) = **`10,986.57 MiB`** (`10.73 GiB`), shard-2 `abs_off = 302,031,424` (`mod 4096 = 576`, `mod 72 = 64` — unaligned for `O_DIRECT`).
- Decode scatter hit `0 / 1,000` 4 KiB page collisions (16 distinct pages/step; **`57.6×` read amplification**).
- Storage-backed bounded PLE cache + `MoESplitHybridExecutor` lifted `Qwen4-35B-A3B` from `0.53 tok/s` (`majflt=4,123,078`) to **`15.13 tok/s`** (`Z6.6`, `28.5×`, RSS `-1,934.0 MiB` vs `llama.cpp 1579b02`, warm `c4096_p512` `133.87 pp` / `4.89 MiB` SSD read) and **`16.10 tok/s`** warm (`Z6.7`). `Gemma-4-E4B` PLE is `1,848.0 MiB` (`Q5_K`).

### 2.3 Concrete Gap Matrix (8 Gaps Found in Current Code)

| # | Gap | Exact Location `[VERIFIED-REPO]` | Impact |
| --- | --- | --- | --- |
| G1 | **W4 Engram bypasses deferred binding** | `zwaan_arch_catalog_mla_next.cpp:682` calls `opt("per_layer_token_embd.weight", false, ple_tok_embd)` unconditionally | `deepseek41` / `hy_v4_flash` (110–180 GB tables) cannot use `PleStorageTable`; would mmap/OOM on bounded-RAM hosts. |
| G2 | **No external `--ple` / standalone Engram GGUF** | `zwaan_ple_storage.cpp:427-472` reads only from the main `NativeGgufModel` | Cannot swap `IQ4_NL` / `Q5_1` / `Q6` / `Q8_0` Engram files independently (`llama.cpp` PR `#31185` parity). |
| G3 | **Single-shard, single-tensor, `shard_index=0u` hardcoded** | `zwaan_ple_storage.cpp:516,652` passes `one_shard{s}` and `PleReadRequest{0u, ...}` | Fails for tables split across multiple shards or multiple per-layer Engram tensors (`engram_embd.weight`). |
| G4 | **Binary residency policy (all-RAM vs 64–512 MiB cache)** | `zwaan_ple_storage.cpp:120-182` (`select_ple_residency_policy`) | Missing **RAM-head pin + SSD-tail bounded row cache**; leaves gigabytes of spare host RAM unused between 512 MiB and full 11–180 GB tables. |
| G5 | **Single in-flight prefetch & single-layer lookahead** | `zwaan_ple_storage.h:255-257,396-403`; `zwaan_moe_split_hybrid.cpp:589` | `pf_active_` allows only **1** batch; cannot overlap multiple Engram layers (`deepseek41`) or speculate/prefetch `L+1`/`L+2` token windows. |
| G6 | **Win32 lacks `FILE_FLAG_NO_BUFFERING`; Linux lacks optional `io_uring`** | `zwaan_ple_io_platform.cpp:288` (`OVERLAPPED` only, no unbuffered sector-aligned path); `zwaan_ple_io.cpp` (`pread` only) | Windows OS standby-cache churn on 15+ GB tables; Linux `pread` worker threads pay syscall/wake overhead on high-QD NVMe (note: keep zero mandatory `liburing` dep!). |
| G7 | **No VRAM hot-row tier & no joint `ExpertCache` budget arbitration** | `zwaan_ple_storage.cpp:499` vs `zwaan_expert_cache.h:154`; `zwaan_moe_split_hybrid.cpp:259-261` | PLE policy ignores `ExpertCache` / heterogeneous pool demand and WDDM/VRAM budgets; always bounces dequantized F32 through host every token. |
| G8 | **`engram_embd.weight` alias & `ple_table_` single-instance assumption** | `zwaan_arch_catalog_mla_next.cpp:472`; `zwaan_qwen2_runner.h:672` | Only accepts `per_layer_token_embd.weight` and holds one `PleStorageTable` per runner; `zwaan_residency.cpp:40-41` checks `"per_layer_token_embd"` only. |

*(Minor note: `zwaan_ple_storage.cpp:150-154` sets `cache_budget_bytes = 0` when RAM is unknown — safe uncached read-through, but worth surfacing in telemetry alongside `io_backend`. `zwaan_ple_storage.cpp:839` is also already approaching the 1000L ceiling and should be split before extending.)*

---

## 3. Proposed General Engram & Async Memory I/O Architecture

**Core invariants:**
- **Strictly decoupled from speculative decoding:** Exposes row-addressed synchronous + ticketed async APIs only. Any drafter (N-gram, MTP, DFlash2) may cancel/drop unused tickets or issue read-only prefetch hints without coupling controller logic.
- **Single budget authority (zero competing loops):** Negotiates inside `ZwaanResourceBudget` + `ResidencyController` + `ZwaanPressureHysteresis`, jointly sizing heterogeneous `ExpertCache`, KV, RAM-head, and SSD-tail cache.
- **Zero mandatory new dependencies:** Pure stdlib + OS APIs (`pread`, optional runtime-probed or compile-flagged `io_uring`, Darwin `F_NOCACHE`, Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`); zero `libllama`, zero `libgomp`, zero `liburing` required at link time.
- **Backwards-compatible C ABI:** `include/zwaan_engine.h` stays **`47/47` frozen**; external `--ple` / Engram path & telemetry belong in CLI/daemon config and additive versioned ext API or `zwaan_native` internal config.

```mermaid
flowchart LR
    Meta["EngramTableSpec\n(embedded or --ple GGUF,\nmulti-shard, alias-aware)"] --> Planner["JointMemoryTierPlanner\n(ZwaanResourceBudget +\nExpertCache + ZwaanHostMemorySnapshot)"]
    Planner --> T0["Tier 0: VRAM Hot-Row Cache\n(optional, raw quant bytes,\npost-KV & post-EC surplus)"]
    Planner --> T1["Tier 1: RAM-Head Pin\n(static/warm prefix or freq head,\ncommit-checked / VirtualLock opt-in)"]
    Planner --> T2["Tier 2: SSD-Tail CLOCK Cache\n(raw quant rows, backward-shift,\nzero 2-hit penalty)"]
    T2 --> Ring["AsyncIoRingQueue\n(bounded depth N, lock-safe\nticket retirement, cancel token)"]
    Ring --> Backends["OS Backends\nLinux pread+DONTNEED / O_DIRECT\n(opt io_uring) | macOS F_NOCACHE\n| Win32 OVERLAPPED+NO_BUFFERING"]
    T0 & T1 & T2 --> Gather["Gather/Dequant Staging\n(ZwaanBufferPool pinned bounce\n-> consumer layer)"]
```

### 3.1 Native Engram Metadata & Multi-Shard Tensor Adapter

1. **Unified `EngramTableSpec`:** Accepts (a) tensor embedded in main `NativeGgufModel` (single or multi-shard range list), OR (b) standalone external `--ple` / `--engram` GGUF opened read-only via `NativeGgufModel` with validated metadata compatibility (`n_rows`, `row_bytes`, `quant_type`, `ple.ngram_size`, `ple.n_heads`, `ple.head_dim`, `engram.token_map` digest when present).
2. **Tensor name resolution (fail-closed):** Recognize `per_layer_token_embd.weight` and `engram_embd.weight` (plus `gemma3n.per_layer_token_embd.weight` where applicable) in `zwaan_residency.cpp:40`, `zwaan_weight_loader.cpp:294`, and `zwaan_arch_catalog_mla_next.cpp:472,682`.
3. **Fix G1 (`register_w4_dense_weights`):** Pass `WeightLoadOptions` / `should_defer_ple_binding()` into `register_w4_dense_weights()` so `deepseek41` and `hy_v4_flash` leave Engram tables unbound (header-only) whenever policy != `RamResident`.
4. **Logical-to-shard mapping:** Replace `shard_index = 0u` (`zwaan_ple_storage.cpp:652`) with a sorted `std::vector<EngramShardSpan>` (`logical_byte_begin`, `logical_byte_end`, `shard_index`, `file_offset`, `file_size`) enabling arbitrary multi-shard splits (even splitting a single logical row cleanly across shard boundaries via two `PleReadRequest`s).
5. **Multi-table / multi-layer registry:** Replace single `PleStorageTable ple_table_` (`zwaan_qwen2_runner.h:672`) with `EngramTableManager` holding `1..K` logical tables keyed by `engram_idx` (or shared backing store with per-layer `head_offset` slices).

### 3.2 Budget-Controlled 3-Tier Residency (RAM-Head + SSD-Tail + Optional VRAM)

Replace the binary `RamResident` vs `64..512 MiB` switch (`zwaan_ple_storage.cpp:120-182`) with monotonic 3-tier allocation:

1. **Tier 1 — RAM-Head Pin (`head_rows` / `head_budget_bytes`):**
   - Contiguous raw quantized slice `[0, head_bytes)` or profiled hot-bucket head pinned in anonymous RAM (when `ZwaanHostMemorySnapshot` leaves `>= 2 * dynamic_os_reserve_bytes` above non-PLE weights, MoE host weights, and active KV/runtime).
   - **OS commit hygiene:** On Windows, check `win_commit_avail_bytes` (`ullAvailPageFile`) before allocating and make `VirtualLock` strictly opt-in/bounded (never crash or exhaust page-file commit if `VirtualLock` fails; fall back cleanly to unlocked RAM or SSD-tail). On Linux, respect `cgroup_limit_bytes` and `zram_compr_bytes` (never double-count anonymous head against `MemAvailable`).
   - **No mmap bloat default:** Prefer explicit sector-aligned read-once into Tier 1 (or opt-in `allow_mmap_ram_resident`) and drop source file pages via `POSIX_FADV_DONTNEED` when host RAM is tight.
   - **Hot-head layout:** For prime-modulo hash tables where `row_id` is uniform across each head, pinning `[0, H)` covers `H / N` uniformly; for real Zipfian/frequency skew, support an optional **offline ARGETRC-style row-frequency pin set** (compact sorted ID bitmap + arena) without penalizing cold uniques in Tier 2.
2. **Tier 2 — SSD-Tail Bounded Row Cache:**
   - Keeps Z6.5's proven **immediate-admit CLOCK/LRU flat open-addressed table** storing raw quantized bytes (`zero` tombstones, `zero` 2-hit/TinyLFU admission filter).
   - Dynamically sized between `[min_cache, max_cache]` from residual spare RAM after Tier 1; shrinks smoothly down to `0` (uncached direct read-through) under `ZWAAN_PRESSURE_ELEVATED` / `CRITICAL` via `ZwaanPressureHysteresis`.
3. **Tier 0 — Optional VRAM Hot-Row Cache (strictly lowest priority after KV + `ExpertCache`):**
   - Disabled by default (`0 B`) whenever discrete VRAM is scarce (e.g., 4 GB laptop GPU) or heterogeneous `ExpertCache` still has uncached CPU MoE experts delivering higher byte-saved/ms ROI.
   - Enabled only when residual VRAM above dynamic driver/KV/EC reserves fits a meaningful slot pool **and** the backend supports raw-quant gather/dequant on-device (eliminates per-token F32 H2D bounce noted at `zwaan_moe_split_hybrid.cpp:259-261`).

### 3.3 Async SSD-Backed Lookup, Bounded Prefetch Ring & Lock-Safe Ticket Retirement

Replace the single-slot `pf_active_` coordinator (`zwaan_ple_storage.h:396-403`) with **`EngramIoQueue`**:
- **Bounded ticket ring (`queue_depth` default `4`, hard cap `32`):** Callers submit `TicketId submit_prefetch(table_id, row_ids, layer_hint, prio)` returning immediately without blocking compute.
- **Lock-safe ticket retirement state machine:** `Free -> Queued -> InFlight -> Ready -> Consumed -> Free` (or `Cancelled -> Drained -> Free`).
  - Buffers live in pre-allocated slab slots sized to `max_rows_per_ticket * row_bytes` (zero per-token heap churn).
  - Lock **never** held across disk I/O or buffer copies.
  - On `cancel(ticket)` or `close()`, a `std::atomic<bool>` cancels unstarted reads, waits strictly for `InFlight` OS I/O completion (`Drained`) before recycling/freeing destination memory (**zero use-after-free under `OVERLAPPED` / `O_DIRECT` / `io_uring`**).
- **Per-layer lookahead overlap:** Before layer `il`, issue prefetch for next Engram layer `next_ple_layer > il` (covering multi-layer `deepseek41` / `hy_v4_flash`, not just `blk.0 -> blk.1`), plus coalesced sorted multi-row reads during prefill.
- **Direct unbuffered I/O alignment & page-cache hygiene:**
  - **Linux:** Keep `PosixPreadMtSortedDontNeed` (interior-page `POSIX_FADV_DONTNEED`) default for unaligned offsets (like Qwen4 `mod 4096 = 576`), plus `PosixODirectMtSorted` with sector-aligned straddle bounce buffer when explicitly enabled or offset-aligned. Future optional `io_uring` backend behind `-DZWAAN_ENABLE_IO_URING=ON` + runtime probe (`io_uring_setup` failure -> clean fallback to `pread`), **zero mandatory link dep**.
  - **Windows:** Add opt-in/auto `Win32OverlappedNoBuffering` (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`) using `GetDiskFreeSpace` / `IOCTL_STORAGE_QUERY_PROPERTY` physical sector alignment (512/4096 B) and per-worker aligned straddle bounce buffers, avoiding OS standby-cache eviction storms; fall back cleanly to buffered `OVERLAPPED` if alignment/FS refuses.
  - **macOS:** Retain `DarwinPreadNoCache` (`F_NOCACHE = 1`).
  - **Read-amp honesty:** Track `logical_miss_bytes`, `aligned_disk_bytes`, `read_amp`, `hit_rate_vram`, `hit_rate_ram_head`, `hit_rate_ssd_cache`, `ticket_wait_stall_us`, `cancelled_tickets`, `io_errors` separately.

### 3.4 Joint Budget & Residency Integration (with Heterogeneous `ExpertCache`)

Add a single pure-function coordinator (`plan_joint_host_vram_tiers()` in `zwaan_engram_budget.cpp`):
1. **Reserve non-negotiable floors first:** OS dynamic reserve (`ZwaanHostMemorySnapshot::dynamic_os_reserve_bytes()`), persistent KV + growth reserve, compute workspace, recurrent state, non-PLE dense/runtime weights.
2. **VRAM allocation order:** `offloaded dense/attn weights -> KV -> heterogeneous ExpertCache (Track 1 byte-budgeted groups) -> optional Engram Tier 0 VRAM hot-row cache` (only from remaining surplus!). Note Windows WDDM: query live adapter budget (`IDXGIAdapter3::QueryVideoMemoryInfo` when compiled on Win32) alongside CUDA `mem_get_info` to detect shared/demoted VRAM pressure early.
3. **Host RAM allocation order:** `non-PLE dense/runtime -> non-reclaimable CPU_REPACK experts -> Engram Tier 1 RAM-head (bounded, commit-safe) -> Engram Tier 2 SSD-tail row cache -> async ring slab buffers`.
4. **One meta-controller:** Feed `ResidencySnapshot` + `EngramIoQueue` stall ratio into `ZwaanPressureHysteresis` (shared thresholds in `zwaan_admission.h:36-49`). On `ELEVATED` shrink Tier 2 cache first; on `CRITICAL` drop Tier 2 to `0` (uncached read-through) and release optional Tier 1 unlocked head before touching KV or thrashing disk swap!
5. **Swap-thrashing prevention:** Never promote into Tier 1 if `disk_swap_free < disk_swap_total/8`, `zram_compr > mem_total/4`, `win_commit_avail < min_avail`, `darwin_pressure >= 4`, or `psi_full_avg10 >= 15.0`. If `major_faults` spike while Tier 1 is active, demote Tier 1 cleanly back to Tier 2.

### 3.5 Cancellation, Error Handling, Bounds Checking & Ownership

- **Zero silent zeros:** Every short read, unexpected EOF, out-of-range `row_id >= n_rows`, negative `i32` index, integer overflow (`checked_mul_u64`/`checked_add_u64`), shard overrun, or checksum mismatch (optional CRC32C on `--ple` headers/manifest) **fails closed** with explicit error status and preserves caller buffer integrity.
- **No partial corruption on cancel:** Cancelled tickets return `cancelled=true` without incrementing `io_errors` and without inserting partial rows into Tier 2 CLOCK cache.
- **Single-owner RAII lifetime:** `EngramTableManager` owns `EngramIoQueue` and `EngramShardSpan` handles; `close()` sets `cancel_flag_`, wakes workers, drains every `InFlight` ticket, joins threads, then frees sector-aligned slab buffers and `ZwaanBufferPool` staging handles (explicit ASan/LSan/TSan invariant).
- **WDDM / `bad_alloc` resilience:** All Tier 1/Tier 2/slab allocations catch `std::bad_alloc` and degrade gracefully to a smaller tier or uncached read-through (`0` crash) while recording exact `detail_reason`.

---

## 4. Phased Implementation Plan, File Map & Blockers

### 4.1 File Map & Honest LOC Estimates (Every File Strictly `<1000L`)

| Phase | File | Status | Est. LOC | Purpose |
| --- | --- | --- | ---: | --- |
| P1 | `engine/include_internal/zwaan_ple_storage.h` | Keep/slim | ~350 | Export `EngramTableSpec`, `EngramShardSpan`, `EngramTierPlan`; keep `PleStorageTable` compat alias. |
| P1 | `engine/src/zwaan_ple_cache.cpp` | New (split from `zwaan_ple_storage.cpp` `839L`) | ~360 | Flat open-addressed CLOCK/LRU Tier 2 cache + Tier 1 RAM-head lookup. |
| P1 | `engine/src/zwaan_ple_storage.cpp` | Shrink | ~520 | `EngramTableManager` + multi-shard span mapping + external `--ple` GGUF open + alias resolution. |
| P1 | `engine/src/zwaan_arch_catalog_mla_next.cpp` | Edit (`782L -> ~795L`) | ~795 | Route `per_layer_token_embd.weight` / `engram_embd.weight` through `should_defer_ple_binding()` (fixes G1, G8). |
| P1 | `engine/src/zwaan_residency.cpp` | Edit | +4 | Match `engram_embd` alongside `per_layer_token_embd`. |
| P2 | `engine/src/zwaan_engram_budget.cpp` | New | ~320 | Pure-function `plan_joint_host_vram_tiers()` (RAM-head + SSD-tail + optional VRAM + `ExpertCache` arbitration + swap/commit guards). |
| P2 | `engine/src/zwaan_w4_eval.cpp` / `zwaan_qwen2_create.cpp` | Minimal wire | +15 (`<995L`) | Wire `EngramTableManager` & `--ple` path (keep `zwaan_qwen2_create.cpp` strictly `<995L`!). |
| P3 | `engine/src/zwaan_engram_io_ring.cpp` | New | ~420 | Bounded ticket ring (`Free->Queued->InFlight->Ready->Consumed/Drained`), multi-layer lookahead, lock-safe retirement. |
| P3 | `engine/src/zwaan_ple_io_platform.cpp` | Edit (`461L -> ~620L`) | ~620 | Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` sector-aligned straddle path + optional compile-flagged Linux `io_uring` shim. |
| Tests | `tests/cpp/test_zwaan_ple_storage.cpp` + `test_zwaan_engram_async_io.cpp` | Extend + New | ~650 | Multi-shard boundary splits, external `--ple` swap, W4 defer, RAM-head + SSD-tail math, cancel/drain TSan+ASan, short-read/overflow fail-closed, pressure demotion. |

*Total estimated net code: **~1,200–1,600 LOC** across 3 phased PRs (zero new mandatory dependencies; zero edits to `include/zwaan_engine.h` `47/47`).*

### 4.2 Real-Checkpoint vs Synthetic Verifiability Matrix

| Target / Scenario | Local Synthetic (ASan/TSan/Release) | Real Checkpoint Availability | Status / Blocker |
| --- | --- | --- | --- |
| `Qwen4-35B-A3B` embedded `per_layer_token_embd` (`10.73 GiB` `IQ4_NL`) | Yes (multi-shard mock) | Yes (HF `unsloth/Qwen4-35B-A3B-UD-Q4_K_M`, 2 shards) | Testable on Colab T4 `--high-mem` (`50+ GiB` RAM); local heavy bench suspended. |
| `Qwen4-35B-A3B` standalone `--ple` (`Q5_1` / `Q6` / `Q8_0`) | Yes (external GGUF mock) | Yes (Unsloth standalone engram files reported public) | Exact HF filenames/SHA-256 to pin before Colab run. |
| `Gemma-4-E4B` (`1.85 GiB` `Q5_K`) | Yes | Yes (existing local/CI family) | Fast sanity check for Tier 1 RAM-head vs Tier 2 SSD-tail. |
| `DeepSeek-V4.1` / `hy_v4_flash` (multi-layer Engram, 110–196B) | Yes (`zwaan_arch_zero_abi` / W4 mocks) | **No** (exceeds consumer/Colab disk & RAM) | Synthetic-only until high-capacity external host available. |
| Win32 `FILE_FLAG_NO_BUFFERING` + WDDM commit budget | Compile-check only on Linux | Requires Windows 11 + NVIDIA GPU runner | CI compile-check on `windows-ci.yml`; runtime HW untested locally. |
| Linux `io_uring` optional backend | Stub + fallback test if kernel allows | Depends on container seccomp (`io_uring_setup` often blocked in CI!) | Keep `pread` default; `io_uring` strictly opt-in behind build flag + runtime fallback. |

### 4.3 Open Blockers & Policy Gates

1. **Direct upstream inspection blocked in sandbox:** Before citing verbatim `strata-relic` license clauses, patch internals, or `DFlash2` GGUF keys, fetch `KyokoTanaami/strata-relic` (`LICENSE`, `benchmarks/linux_rtx3060/SUMMARY.md`, patch list) outside the offline sandbox.
2. **File-size gate:** `engine/src/zwaan_qwen2_create.cpp` (`980L`) and `engine/src/zwaan_ple_storage.cpp` (`839L`) must be kept under `1000L` (split `zwaan_ple_cache.cpp` first in P1).
3. **CI/Nightly sanitizer sync:** Every new `.cpp` (`zwaan_ple_cache.cpp`, `zwaan_engram_budget.cpp`, `zwaan_engram_io_ring.cpp`) must be registered in `engine/CMakeLists.txt`, `.github/workflows/ci.yml` (`EC_PROD_SRCS`), and `.github/workflows/nightly.yml` (if linked by `test_paged_kv_asan`).
4. **Dependency policy:** Keep `liburing` **optional** (never mandatory); Windows DXGI WDDM queries link `dxgi` only on `WIN32` behind `#if defined(_WIN32)`.
5. **Thermal / hardware gate:** Local heavy CPU/GPU benchmarks remain suspended; throughput validation of RAM-head vs SSD-tail vs `O_DIRECT`/`NO_BUFFERING` requires Colab / external Windows/Linux NVMe+SATA hosts.
6. **Public API gate:** Adding `--ple` to CLI/`zwaand` is non-breaking; exposing Engram tier controls or telemetry in `include/zwaan_engine.h` is **blocked** (`47/47` frozen) — use additive versioned ext ABI or internal/daemon config.
