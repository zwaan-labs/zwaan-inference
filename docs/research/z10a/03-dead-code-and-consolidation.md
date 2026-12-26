# Z10-A.3 — Dead Code, Antipatterns, Line-Count Census & Consolidation (`6c909ff7`)

> **Snapshot:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (read-only static audit; zero production edits, zero deletions)  
> **Mandate:** 13 antipatterns, `CROSS-REF-30-BLKTBL`, exact `wc -l` census (`>=700L`), and mandatory safety checks before any `REMOVE_CANDIDATE` label.  
> **Hard invariants:** 47 frozen C ABI symbols (`include/zwaan_engine.h`), zero `libllama`, zero `libgomp`, unpatched CUDA/local Z6–Z7 GGML `1579b02` (CPU CI/release workflows + `scripts/build_backend.sh:162` apply `engine/patches/ggml-cpu-q40-repack-pr33386.patch`).  
> **Epistemic labels:** `[VERIFIED-SRC]` = verified directly in `6c909ff7` source; `[MEASURED-REF]` = from `handoffs/z77-to-z10a-issues.json`; `[ESTIMATED]` = analytical formula/cost.

---

## 1. Exact `wc -l` Source Census (`>= 700` Lines)

Exact command executed on `6c909ff7`:
```sh
wc -l engine/src/*.cpp engine/include_internal/*.h \
  $(find rust/crates -path '*/src/*.rs' -o -path '*/src/**/*.rs') \
  | awk '$1 >= 700 && $2 != "toplam" && $2 != "total"' | sort -rn
```
Result: **52 files >= 700 lines** (`2` at/above 1000L hard ceiling, `5` in 950–999L, `31` in 800–949L, `14` in 700–799L).

### 1.1 Hard-Ceiling Violations & Critical Approach (`>= 950L`, 7 files)

| Lines | File | Tier | Proposed Split Boundaries |
|---:|---|---|---|
| **1200** | `rust/crates/zwaan-core/src/engine/mod.rs` | `>1000L VIOLATION` | Split into `engine/{handle,model,context,tokenize,sampling}.rs` (`lines 112-352`, `353-664`, `700-909+`). |
| **1000** | `rust/crates/zwaan-cli/src/main.rs` | `=1000L AT CEILING` | Extract Win32 PID helpers (`lines 66-203`) -> `process.rs`; dispatch arms -> `dispatch.rs`. |
| **992** | `engine/src/zwaan_qwen2_lifecycle_seq.cpp` | `>=950L CRITICAL` | Split seq/prefix/migrate (`lines 244-540`) from routing-trace/stats/eval-adapters (`lines 541-695+`). |
| **975** | `rust/crates/zwaan-core/src/config.rs` | `>=950L CRITICAL` | Split constants/enums (`lines 9-158`) + legacy path resolution (`line 400+`) from `ZwaanConfig` validation/IO. |
| **966** | `engine/src/zwaan_gguf_loader.cpp` | `>=950L CRITICAL` | Split shard validation/discovery (`lines 130-456`) from `NativeGgufModel` positional-read/hash (`lines 679-966`). |
| **955** | `rust/crates/zwaan-cli/src/bench.rs` | `>=950L CRITICAL` | Extract benchmark runner arms & JSON/report assembly into `bench/`. |
| **954** | `rust/crates/zwaan-core/src/planner/candidates_tests.rs` | `>=950L CRITICAL` | Split test suites by concern (auto-q8_0 gates vs multi-objective ranker vs explainability). |

### 1.2 Split-Recommended Tier (`800–949L`, 31 files)

| Lines | File | Lines | File |
|---:|---|---:|---|
| 944 | `rust/crates/zwaand/src/inprocess.rs` | 851 | `engine/src/llama_ref_lifecycle.cpp` *(legacy ref)* |
| 929 | `engine/src/zwaan_arch_desc.cpp` | 847 | `rust/crates/zwaan-core/src/command/mod.rs` |
| 919 | `rust/crates/zwaan-core/src/planner/native_plan.rs` | 846 | `rust/crates/zwaan-core/src/scheduler/policy.rs` |
| 906 | `rust/crates/zwaan-cli/src/bench_report/sanitize.rs` | 838 | `rust/crates/zwaan-cli/src/bench_report/mod.rs` |
| 905 | `rust/crates/zwaan-core/src/planner/adaptive_cost.rs` | 838 | `engine/src/zwaan_ple_storage.cpp` |
| 900 | `engine/src/zwaan_moe_split_hybrid.cpp` | 835 | `rust/crates/zwaan-core/src/adaptive_control/controller.rs` |
| 892 | `engine/src/zwaan_kv_cache.cpp` | 834 | `engine/src/zwaan_tokenizer.cpp` |
| 888 | `rust/crates/zwaan-core/src/gguf.rs` | 832 | `engine/src/zwaan_paged_kv_alloc.cpp` |
| 880 | `rust/crates/zwaand/src/openai.rs` | 831 | `engine/include_internal/zwaan_admission.h` |
| 879 | `engine/src/zwaan_qwen2_create.cpp` | 830 | `rust/crates/zwaan-core/src/engine/ffi.rs` |
| 874 | `engine/src/zwaan_moe_split_prefill.cpp` | 826 | `rust/crates/zwaan-core/src/hw_discovery/mod.rs` |
| 873 | `engine/src/zwaan_qwen2_eval.cpp` | 815 | `engine/src/zwaan_qwen2_graph.cpp` |
| 863 | `engine/include_internal/zwaan_platform.h` | 807 | `engine/src/zwaan_recurrent_state.cpp` |
| 857 | `engine/src/zwaan_moe_streamer.cpp` | 804 | `rust/crates/zwaan-core/src/hw_discovery/providers.rs` |
| 851 | `rust/crates/zwaan-cli/src/bench_report/native.rs` | 804 | `rust/crates/zwaan-core/src/hw_discovery/gpu.rs` |
| | | 802 | `rust/crates/zwaand/src/supervisor.rs` |

### 1.3 Watchlist Tier (`700–799L`, 14 files)

`788` `engine/src/zwaan_moe_split_exec.cpp` · `781` `engine/src/zwaan_paged_kv_migrate.cpp` · `781` `engine/src/zwaan_expert_cache.cpp` · `778` `rust/crates/zwaand/src/inprocess_plan.rs` · `750` `rust/crates/zwaand/src/inprocess_http.rs` · `747` `rust/crates/zwaan-core/src/planner/mod.rs` · `733` `rust/crates/zwaan-core/src/scheduler/core/plan.rs` · `728` `rust/crates/zwaan-cli/src/doctor.rs` · `725` `rust/crates/zwaan-core/src/safety_floor.rs` · `721` `rust/crates/zwaan-core/src/planner/candidates.rs` · `715` `rust/crates/zwaand/src/api.rs` · `713` `rust/crates/zwaan-core/src/scheduler/prefix_cache/mod.rs` · `708` `rust/crates/zwaan-core/src/planner/adaptive.rs` · `702` `engine/include_internal/zwaan_qwen2_runner.h`.

*(Outside the C++/Rust `src/` glob, also flag: `zwaan/native.py` = **901L**, `rust/crates/zwaan-core/examples/z3_bench.rs` = **778L**.)*

---

## 2. Audit of All 13 Required Antipatterns

### 2.1 Duplicate Code Paths (`CONSOLIDATE`)
| Area | Evidence (`file:line`) | Impact |
|---|---|---|
| Three overlapping memory/VRAM planners | `engine/src/zwaan_memory_estimate.cpp:41-193` vs `rust/.../planner/adaptive.rs:581` + `native_plan.rs:276` vs legacy `vram_planner.rs:113-235` | Reserve, overhead, and KV-byte formulas can drift silently between pre-init Rust plan and post-load C++ reality. |
| Dual contiguous vs paged KV paths | `engine/src/zwaan_kv_cache.cpp:1-892` vs `engine/src/zwaan_paged_kv_{alloc,caps,compact,migrate,seq,share}.cpp` (~3,400L+ combined); dual branches in `zwaan_qwen2_eval.cpp:564-668`, `zwaan_qwen2_create.cpp:265+` | Feature drift: single-token delta mask works only on contiguous KV (`zwaan_qwen2_eval.cpp:645-649`), not paged KV. |
| Dual MoE split decode executors | `engine/src/zwaan_moe_split_exec.cpp:1-788` vs `engine/src/zwaan_moe_split_hybrid.cpp:1-900` | Duplicated staging, hit/miss partition, `memcpy` bounce, and PLE upload logic (`zwaan_qwen2_graph.cpp:89` vs `_hybrid.cpp:741`). |
| Duplicated math/overflow helpers | `checked_add_u64`/`checked_mul_u64`/`align_up` redefined in `zwaan_gguf_loader.cpp:32-44`, `zwaan_weight_loader.cpp:20-38`, `zwaan_kv_cache.cpp:18`, `zwaan_moe_streamer.cpp:25-33`, `zwaan_expert_cache.cpp:31-41`, `zwaan_ple_storage.cpp:26-42`, `zwaan_moe_split_prefill.cpp:20` | 7+ identical helper definitions (`sat_add_u64`/`align_up_*`); extract one internal header `zwaan_checked_math.h`! |
| Duplicate CLI/daemon config & preflight | `rust/crates/zwaan-core/src/command/mod.rs:1-847` (subprocess argv/env) vs `rust/crates/zwaand/src/inprocess_plan.rs:214-372` (in-process) vs `zwaan-cli/src/main.rs:1-1000` | Subprocess and in-process modes maintain separate validation and flag-resolution paths. |
| Duplicate `process_memory` & `nvml` wrappers | `engine/include_internal/zwaan_platform.h:333,392` + `zwaan_residency.cpp:170` wrapper; `hw_discovery/gpu.rs:291` + `telemetry/gpu.rs:432` | Extra layers and redundant OS queries. |
| Duplicate SSE error formatting | `rust/crates/zwaand/src/openai.rs:476-478,510-512` vs `inprocess_http.rs:542-553,651-733` | Minor; unify error event builder. |

### 2.2 Dead or Unreachable Code
- **Verified absent feature, NOT dead code:** Dynamic expert LRU is mentioned only in design comments (`engine/include_internal/zwaan_expert_cache.h:14`); `ExpertCacheMode` defines only `Off`, `Static`, `Lfu` (lines 37-41). Zero unreachable LRU code exists.
- **Build-gated transition code (NOT unreachable — do NOT delete without retirement gate):**
  - `engine/src/argus_abi_compat.cpp` + `include/argus_engine.h` — compiled **only** when `-DZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON` (default `OFF`, `engine/CMakeLists.txt:14,206-210`).
  - `engine/src/llama_ref_{lifecycle,exec}.cpp` + `llama_ref_internal.h` — compiled **only** when `-DZWAAN_BUILD_REFERENCE=ON` (default `OFF`, `engine/CMakeLists.txt:13,257-260`).
  - `argus_cache/csrc/` — included **only** when `ZWAAN_BUILD_REFERENCE=ON` (`engine/CMakeLists.txt:277`); zero native build dependency (line 69).
- **Candidate dead/stale check:** `engine/src/zwaan_qwen2_graph.cpp:279-282` unconditionally calls `ggml_build_forward_expand(gf, inp_mask)` when `qsa_active_` even if every attention layer uses sparse QSA mask (kept intentionally as allocation placeholder — comment line 280). **Status:** `[VERIFIED-SRC]`, intentional, not dead code.

### 2.3 Legacy ARGUS & Reference-Backend Assumptions
| Surface | Exact Location (`file:line`) | Live Status |
|---|---|---|
| Legacy C ABI compat shim | `engine/src/argus_abi_compat.cpp:1-250+`, `include/argus_engine.h:1-378`, `engine/CMakeLists.txt:14,206-246` | Build flag `OFF` by default; excluded from wheel `MANIFEST.in:15-16`. |
| Reference `libllama` backend | `engine/src/llama_ref_lifecycle.cpp` (851L), `llama_ref_exec.cpp` (687L), `engine/CMakeLists.txt:13,257-302` | Build flag `OFF` by default; `ARGUS_{CUDA,HIP,VULKAN,METAL}` defines at lines 264-270. |
| Legacy CUDA headers dir | `argus_cache/csrc/` (`engine/CMakeLists.txt:277`; `MANIFEST.in:13` prunes it) | Zero native target dependency; transition reference only. |
| Env var `ARGUS_VOC_DIR` | `rust/crates/zwaan-core/src/command/mod.rs:543` | Still actively read by subprocess command builder! |
| Env var `ARGUS_RS_GPU_OPT` | `rust/crates/zwaan-cli/src/tuner/mod.rs:228`, `tuner/candidates.rs:262` | Actively emitted by tuner candidates! |
| Env var references in help/CLI | `rust/crates/zwaan-cli/src/cli.rs:58,147` (`ARGUS_ADAPTIVE_MTP`), `profile.rs:232` (`ARGUS_DECODE_PROFILE`) | User-facing help text still references `ARGUS_*`. |
| API/JSON aliases | `zwaand/src/openai_validate.rs:38,71,349,353,437,441`, `openai.rs:48` (`argus_routing`); `chat_proxy.rs:556` (`argus_voc`) | Retained as compat aliases for upstream/legacy clients. |
| Legacy runtime dir | `rust/crates/zwaan-core/src/config.rs:400` (`~/.argus_runtime`) | Legacy fallback path lookup. |
| Binary trace magic | `engine/src/zwaan_expert_cache_lfu.cpp:46` (`"ARGETRC\0"`) | On-disk calibration profile format identifier — renaming breaks existing traces without v2 reader. |
| Rust FFI legacy symbol fallback | `rust/crates/zwaan-core/src/engine/ffi.rs:541-635` (`sym!(b"zwaan_*", b"argus_*")`) | Restricted strictly to `EngineImplementation::Reference` (`allow_legacy`, line 541); `Native` requires canonical `zwaan_*`. |
| Stale doc comments | `rust/crates/zwaan-core/src/engine/types.rs:1,7` (`libargus_native_engine.so`), `examples/g1_fourway_rust.rs:1` | Comments/example only. |

### 2.4 Redundant Abstractions & Passthrough Wrappers
- `engine/src/zwaan_residency.cpp:47-49`: `host_page_size()` is a 1-line passthrough to `platform::page_size()`.
- `engine/src/zwaan_residency.cpp:170`: `probe_process_memory()` wraps `platform::probe_process_memory()` (`zwaan_platform.h:333,392`).
- `engine/src/zwaan_native_abi_exec.cpp` (676L) / `lifecycle.cpp` (648L): required C ABI boundary (**KEEP** — frozen 47 symbols, exception-to-status guard).
- `rust/crates/zwaan-core/src/vram_planner.rs`: thin separate planning layer duplicating `planner/mod.rs` + `planner/adaptive.rs` (`CONSOLIDATE`).
- `rust/crates/zwaand/src/inprocess_plan.rs:133-150`: adapter trait wrapper for chat/tokenize calls (useful for testability — keep only if unit tests mock it; otherwise minor).

### 2.5 Unnecessary Memory Copies
| Location (`file:line`) | Copy Description | Cost / Fix |
|---|---|---|
| `engine/src/zwaan_paged_kv_share.cpp:496` | `query.token_ids.assign(tokens.begin(), tokens.begin() + (b_start + n_valid))` per block `lb` | $O(B^2 \cdot \text{bs})$ CPU copy; fix via chained hash (ALG-18). |
| `rust/.../prefix_cache/trie.rs:142-146` | `.children.get(&h).cloned().unwrap_or_default()` every trie hop in `insert_path` | Heap copy of bucket `Vec<u64>` per token edge; borrow instead. |
| `engine/src/zwaan_moe_split_exec.cpp:696-703` | `memcpy` `h_moe_in_` -> `c_moe_in_`, `miss_ids`, `miss_w`, `c_miss_sum_` -> `h_miss_sum_` per layer | Bind CPU tensor data pointers directly to host packet slices (`0` bounce). |
| `engine/src/zwaan_moe_split_hybrid.cpp:746,834-841` | Identical CPU/GPU staging `memcpy` bounces + PLE raw->f32 copy | Eliminate bounce; keep pinned tensor pointer directly. |
| `engine/src/zwaan_qwen2_eval.cpp:676` | `std::memcpy(buf.data(), src, nb)` into pinned QSA buffers every step | Write QSA plan directly into pinned host buffer. |
| `engine/src/zwaan_moe_streamer.cpp:81-84` | P3 `host_stage_buf` CPU `memcpy` bounce before PCIe H2D | Evaluate `cudaHostRegister` zero-bounce DMA (see `z5-competitive-architecture-study.md:68`). |
| `engine/src/zwaan_gguf_loader.cpp:97-103` | 64 KiB `cache_buf` -> `dst` double copy on small metadata reads | Acceptable (startup only; saves 500K syscalls). |

### 2.6 Duplicate Telemetry
- `rust/crates/zwaan-core/src/telemetry/gpu.rs:413` calls `discover_gpus_with_paths(...)` (which already fetches NVML metrics at `hw_discovery/gpu.rs:291`), **drops** them, then line `432` calls `query_nvml_by_bus_ids` again!
- `engine/src/zwaan_qwen2_create.cpp:648-656` duplicates `hw_prof_` fields into `stats_.hw_*` (benign snapshot, keep synced).
- `engine/src/zwaan_residency.cpp:423` + `zwaan_admission.h:451,463` independently invoke `platform::probe_process_memory()` (`/proc/self/status`, etc.) when snapshot already captured host RAM.

### 2.7 Repeated Hardware Probes
| Probe | Sites (`file:line`) | Frequency |
|---|---|---|
| `nvmlInit_v2` / `nvmlShutdown` + symbol load | `hw_discovery/providers.rs:21,366,384` (invoked from both `hw_discovery/gpu.rs:291` and `telemetry/gpu.rs:432`) | **2× per telemetry poll!** (Keep D3cold safety guard, share handle or reuse first result.) |
| `opendir("/sys/class/hwmon")` + `/sys/class/thermal` | `engine/include_internal/zwaan_platform.h:816-858`, called at `zwaan_qwen2_eval.cpp:221` | **Every 32 decode tokens** (~1×/s); cache path/fd once at init! |
| `ggml_backend_dev_memory` (CUDA ctx query) | **9 native files / 11 call sites** (+1 legacy `llama_ref_exec.cpp:459`): `zwaan_qwen2_eval.cpp:247` (**every eval in `Auto`!**), `zwaan_moe_split_exec.cpp:283`, `zwaan_moe_split_prefill.cpp:383`, `zwaan_weight_loader.cpp:509`, `zwaan_moe_streamer.cpp:312`, `zwaan_expert_cache.cpp:225,522`, `zwaan_expert_cache_lfu.cpp:588,614`, `zwaan_native_abi_exec.cpp:388`, `zwaan_qwen2_create.cpp:771` | Per-eval in `Auto` mode + every realloc/stats call; rate-limit in decode! |
| `probe_mapped_file_residency` (`mincore`) | `engine/src/zwaan_memory_estimate.cpp:111`, `zwaan_residency.cpp:410,435,440+` | Scans every expert tensor on each estimate/snapshot. |
| `nvidia-smi` subprocess fallback | `hw_discovery/providers.rs:680`, `hw_discovery/gpu.rs:551,610`, `telemetry/gpu.rs:503,523` | Windows/no-NVML fallback (50–150 ms per spawn). |

### 2.8 Excessive Synchronization
- **`engine/src/zwaan_moe_split_exec.cpp:602,731`:** Per-layer `ggml_backend_synchronize(gpu_backend_)` (2 host-blocking GPU syncs on layer 0 / 1 per layer thereafter = **30–48 syncs per decode token** on standard MoE!). Unavoidable when CPU misses feed next layer; *avoidable* on consecutive all-hit layers if GPU graph chained.
- **`engine/src/zwaan_moe_split_prefill.cpp:524,635,693-695`:** Per-layer `ggml_backend_synchronize` + blocking `ggml_backend_tensor_get`/`set` inside prefill loop.
- **`engine/src/zwaan_buffer_pool.cpp:226-256`:** Holds `std::mutex mu_` across `O(S)` scan AND blocking `ggml_backend_event_synchronize`.
- **`engine/src/zwaan_paged_kv_compact.cpp:102,154`:** Holds `PagedKvCache::mu_` across synchronous multi-layer block copies + checksums.
- **`engine/src/zwaan_paged_kv_share.cpp:576`:** Holds `mu_` during synchronous demotion (`async=false`).
- **`engine/src/zwaan_expert_cache_lfu.cpp:454-455,507-510`:** Promoter syncs `ready_event` per promoted expert (off-thread, OK); `resize_slots` does full global sync on both backends (rare).
- **`engine/src/zwaan_moe_split_hybrid.cpp:600`:** Per-token `drain_ple` barrier.

### 2.9 Unnecessary Format Conversions
- `engine/src/zwaan_qwen2_eval.cpp:641-642`: Recomputes `f32_to_f16_mask(0.0f)` and `f32_to_f16_mask(-INFINITY)` per upload (trivial, hoist `constexpr`).
- `engine/src/zwaan_moe_split_hybrid.cpp:741-750` & `zwaan_qwen2_graph.cpp:89-104`: CPU dequantizes quantized PLE rows -> F32 pinned staging buffer -> H2D instead of quantized H2D + GPU `ggml_cast` (4×–8× larger PCIe transfer when PLE is Q4/Q8!).
- `engine/src/zwaan_sampling.cpp:358-364`: `float` logits -> `double` `std::exp` over `k` candidates (up to 262K floats if `top_k=0`).
- `rust/crates/zwaan-core/src/hw_discovery/providers.rs:542-553`: Hex PCI `device_id` format normalization between `nvidia-smi` (`0x25A010DE`) and sysfs (`0x25a0`) — necessary for dedup, keep.

### 2.10 Repeated Tensor Metadata Lookups *(Nuance Verified)*
- **Good news:** `NativeGgufModel::find_tensor` (`engine/src/zwaan_gguf_loader.cpp:679-683`) is **$O(1)$ `std::unordered_map<std::string, size_t>`** (`zwaan_gguf_loader.h:288`), NOT a linear scan!
- **Remaining waste:**
  - Callers allocate temporary `std::string` keys (`"blk." + std::to_string(il) + ...`) on repeated startup lookups: `zwaan_weight_loader.cpp:224-226,295,327`, `zwaan_expert_cache.cpp:385`, `zwaan_memory_estimate.cpp:108`.
  - `zwaan_gguf_kv.cpp:15-147`: calls `gguf_find_key(ctx, key)` (linear scan inside GGML) on every metadata fetch at open.
  - True $O(N^2)$ linear scans exist in **interval overlap checks**: `zwaan_repack_loader.cpp:72` and `zwaan_residency.cpp:358`.

### 2.11 Hot-Path Heap Allocations (Decode / Prefill / Per-Request)
| File:Line | Allocation Inside Loop / Hot Call | Path |
|---|---|---|
| `engine/src/zwaan_qwen2_eval.cpp:121,152,184,312,548` | `std::vector<int32_t> zero_sids`, `seq_cells` (`vector<vector<pair>>`), error `std::string`s | Eval |
| `engine/src/zwaan_qwen2_eval_split.cpp:61,90,113,127,216,253,285,441` | `std::vector<float> embd_row`, `std::vector<uint32_t> slots`, `prev_toks` | Split eval |
| `engine/src/zwaan_moe_split_prefill.cpp:453,466-473,637-638,689` | `swa_slots`, `h_topk`, `h_weights`, `h_moe_in`, `h_miss_sum`, `acquired_slots`, `exp_slot_map`, `uniq_miss`, `hit_tok/slot/w`, `miss_tok/eid/w`, **`hS`**, **plus `ggml_init` + `gpu_tmp` alloc/free per layer!** | Prefill |
| `engine/src/zwaan_sampling.cpp:162,252,258,358` | `std::unordered_map counts`, `sorted_counts`, `std::vector<double> probs(k)`, `std::string(data, len)` | Decode |
| `engine/src/zwaan_tokenizer.cpp:513,522,598-602,633,655,662` | Per-codepoint/byte `std::string`, `std::list<Frag>` nodes, `substr` copies | Tokenize |
| `engine/src/zwaan_paged_kv_share.cpp:476,482,496` | `matched`, `PrefixIdentity`, full `token_ids.assign(...)` per block `lb` | Prefill |
| `engine/src/zwaan_paged_kv_compact.cpp:117,128` | `free_slots`, `movable` vectors | Compact |
| `engine/src/zwaan_ple_storage.cpp:610` | `std::unordered_map<uint64_t, size_t> miss_first_pos` per `gather_batch` | PLE hot |
| `engine/include_internal/zwaan_platform.h:818-855` | `std::ifstream` + `std::string` per hwmon/thermal dir entry (every 32 tok) | Decode |
| `engine/src/zwaan_gguf_loader.cpp:942` | `std::vector<uint8_t> chunk(1 MiB)` per unmapped tensor hash | Startup |
| `rust/.../prefix_cache/trie.rs:145` | `children.get(&h).cloned()` `Vec<u64>` per trie hop | Prefill |
| `rust/.../telemetry/gpu.rs:427-431` | `Vec<String>` active bus IDs + `Vec<GpuDeviceMetrics>` per poll | Telemetry |
| `rust/.../zwaand/src/body_limit.rs:43` | `req.uri().path().to_string()` per POST/PUT/PATCH | HTTP |

### 2.12 Static Thresholds / Magic Numbers Ledger
| Component | Constant / Value | Source (`file:line`) | Risk |
|---|---|---|---|
| Adaptive planner fallbacks | `DDR=24.0`, `PCIe=3.0`, `pageable=0.55`, `VRAM_disc=192.0`, `VRAM_uma=100.0`, `SSD=0.50`, `rot=0.14 GB/s` | `planner/adaptive.rs:23-29` | Mis-ranks GPUs when active PCIe probe missing (`#29`). |
| Adaptive planner latencies | `layer_sync=120µs`, `gpu_launch=45µs`, `cpu_dispatch=80µs`, `moe_ddr_eff=0.50`, `ple_cold_16=1.50ms` | `planner/adaptive.rs:30-42` | Tuned on i5-11300H + 3050 Ti; may overfit L4/A100/Apple! |
| Candidate planner gates | `MAX_HEAD_DIM_AUTO_Q8=256`, `PCIE_SMALL_XFER_MS=0.035`, `ctx_floors=4096/2048` | `planner/candidates.rs:29-34` | Uncalibrated across SM75–SM100. |
| Legacy planner constants | `DEFAULT_VRAM_RESERVE=512`, `COEXIST=1024`, `CPU_REPACK_MIN_RAM=6144`, `GPU_MOE_OVH=240`, `HOST_MARGIN=1024 MiB` | `planner/mod.rs:43-54` | Diverges from `safety_floor.rs` & `policy.rs` (`256..2048 MiB`). |
| PLE hit-rate ladder | `32/16/8/>0 MiB -> 0.69/0.65/0.60/0.50`, rotational `10.0×` | `planner/ple_cost.rs:67-82` | Ignores vocab size / zipf skew. |
| Expert cache LFU | `reserve=256 MiB`, `decay=0.995`, `hysteresis=1.15`, `min_admit=1.5`, `cooldown=8`, `max_promo=2` | `zwaan_expert_cache.h:300-307` | Static across fast PCIe Gen4/5 vs Gen3 x4. |
| Closed-loop controller | PSI `some 15/10, 35/15`, `full 5/3, 15/5`; reserve `+25%/+50%`; swap `6.25%/2%`; majflt `64/16`; kv `85/70, 95/85`; dwell `5s/3s`; `5` samples; `64 MiB` quantum; `2s` cooldown | `adaptive_control/controller.rs:93-121` | Diverges from `zwaan_admission.h`! |
| C++ `zwaan_admission.h` | reserve `6%` clamped `[256,2048] MiB`; PSI `some>=15/45`, `full>=5/20`; elevated avail `reserve*7/4` (`+75%`) | `zwaan_admission.h:135-170` | **Directly contradicts `controller.rs`!** |
| CPU threadpool & thermal | `kDefaultCpuThreadpoolPoll=5`, throttle `>=92°C` / clear `<80°C`, check every `32` tok | `zwaan_cpu_threadpool.h:28`; `zwaan_qwen2_eval.cpp:220-225` | Fixed laptop thermal band; untested on desktop/non-SMT (`#33`). |
| `ZwaanBufferPool` slack | `max(2x, +64 KiB)` | `zwaan_buffer_pool.cpp:231` | Reasonable; could tune for large KV slabs. |

### 2.13 Contradictory Adaptive Controllers Matrix
Five independent controllers react to overlapping memory/latency signals **without a single shared threshold schema**:

| Signal | `adaptive_control/controller.rs` | `safety_floor.rs` + `scheduler/policy.rs` | `zwaan_admission.h` + `zwaan_residency.cpp` | `zwaan_expert_cache` | Contradiction / Risk |
|---|---|---|---|---|---|
| Host reserve floor | Uses `SafetyFloorHeadroom` | `[256, 2048] MiB` (`policy.rs:17-18`, `safety_floor.rs:8-9`) | `6%` clamped `[256, 2048] MiB` (`zwaan_admission.h:135-141`) | `dynamic_os_reserve_bytes()` | `planner/mod.rs:54` separately uses `1024 MiB` static margin! |
| Elevated host margin | **`+25%` enter / `+50%` exit** (`lines 93-94`) | Headroom `<0` triggers breach | **`+75%` (`reserve * 7 / 4`)** (`line 170`) | `ample_ram_floor = max(2*res, 2 GiB)` (`h:238`) | **CONFLICT:** C++ flags `ELEVATED` (and alters `madvise`) while Rust stays `NORMAL`! |
| Linux PSI `Critical` | **`some>=35.0, full>=15.0`** (`lines 100-103`) | Driven by controller | **`some>=45.0, full>=20.0`** (`line 147`) | Driven by `pressure_level()` | **CONFLICT:** Rust enters `CRITICAL` (freezes prefix cache, sheds seqs) while C++ thinks `ELEVATED`! |
| Hysteresis / damping | 3-band, dwell `5s/3s`, `5` healthy samples, `64 MiB` quantum, `2s` cooldown | Lock-free seqlock republish | **Stateless instantaneous** (zero dwell/hysteresis!) | Independent reactive `enforce_vram_reserve` (`256 MiB`) | **Oscillation risk:** C++ can thrash `madvise` or shrink expert cache before Rust cooldown expires! |
| Swap trigger | `delta >= 6.25%` total swap (`line 104`) | Headroom only | `proc_vmswap > max(32 MiB, RAM/256)` (`line 159`) | Check `zwaan_admission.h` | Rate-delta (Rust) vs absolute-bytes (C++) fire differently on long-running daemons with old cold swap pages! |
| Thermal throttle | None | None | None | None (`zwaan_qwen2_eval.cpp:224` shrinks CPU threads independently at `92°C`) | Uncoordinated with `controller.rs` ITL trigger (`ratio=0.90`). |

---

## 3. `CROSS-REF-30-BLKTBL` — True Block-Table Paged Attention vs Current Slab-Row Scatter

> **Reference:** `handoffs/z77-to-z10a-issues.json` (`CROSS-REF-30-BLKTBL`, primary `#30` handoff to `z9`).

**Current implementation on `6c909ff7` `[VERIFIED-SRC]`:**
- Physical KV lives in one contiguous slab `[n_kv_slab, ...]` per layer, allocated to `padded_ctx = ((n_ctx+255)/256)*256` on GPU FlashAttention (`zwaan_qwen2_create.cpp:270-273`).
- Writes scatter via `ggml_set_rows(ctx, kv_k, k_flat, layer_kv_idxs)` (`zwaan_qwen2_graph.cpp:591-592`, `zwaan_moe_split_prefill.cpp:154-155`).
- Attention reads the **entire dense slab span** (`max_slot_end * block_size` rows) gated by a dense **4D `KQ_mask` tensor** (`[n_kv, n_tokens, 1, 1]`, F16 if FA else F32, `zwaan_qwen2_graph.cpp:266-290`), refilled densely every eval (`zwaan_qwen2_eval.cpp:564-608`, zero delta reuse on paged path).
- Fragmentation forces synchronous tail-first compaction (`zwaan_paged_kv_compact.cpp:96-184`) under `mu_`.

**Analytical overhead under fragmentation `[ESTIMATED]`** (assuming `block_size=16`, `active_tokens=2048` scattered near `slot_end=8192`, `75%` fragmented holes, `F16` FA mask vs `F32` non-FA):

| Metric | Current Slab-Row Scatter + Dense `KQ_mask` | True Block-Table Paged Attention (vLLM/FlashInfer style) | Delta |
|---|---|---|---|
| `KQ_mask` CPU fill + H2D (decode `n_tok=1, n_kv=8192`) | `16 KiB` F16 / `32 KiB` F32 **every token** | `0 B` mask (`O(B_live) = 128 * 4 B = 512 B` block IDs) | **-32× to -64×** mask bytes |
| `KQ_mask` CPU fill + H2D (prefill `n_tok=512, n_kv=8192`) | **`8.0 MiB` F16 / `16.0 MiB` F32** per chunk | `512 B` block table (`O(B_live)` integers) | **-16,384×** mask bytes |
| FA KV DRAM/VRAM tiles scanned (`n_kv=8192`, `2048` live) | Scans all `8192` rows (**4× wasted bandwidth**, holes masked to `-INF`) | Scans only `128` live blocks (`2048` rows) | **4× less KV traffic** |
| Non-FA masked-hole drift (`CROSS-REF-FA-OFF`) | Exposed to `-INF` hole reduction drift (`max_abs=0.4457`, `[MEASURED-REF]`) | Eliminated (never visits unallocated holes) | Exact sparsity |
| Compaction stalls (`compact_tier`) | Needed to shrink `slot_end` | **Not needed** (free blocks anywhere usable at 0 penalty) | Eliminates `mu_` copy stall |
| GGML patch requirement | **Zero new patches** (CUDA/local Z6–Z7 unpatched `1579b02` `set_rows` + `flash_attn_ext`; CPU CI/release + `scripts/build_backend.sh:162` apply only `pr33386` Q4_0 repack) | **Requires new CUDA/CPU kernel** (`ggml_flash_attn_paged` or upstream PR) | Blocked by no-new-GGML-patch invariant |

**Recommendation:** Short-term (Z10-B, **zero new GGML patch** beyond existing CPU CI/build `pr33386`): implement paged single-token delta `KQ_mask` update (`ALG-15`) + chained $O(N)$ prefix hash (`ALG-18`) + non-blocking compaction. Medium-term (isolated research branch / upstream `ggml-org/llama.cpp` RFC): prototype indirect block-table `flash_attn_ext` kernel and measure SM86/SM75 throughput at 8K–64K (`#39`).

---

## 4. Mandatory `REMOVE_CANDIDATE` Safety Check Matrix

Every legacy, transitional, or suspicious item was checked against **all 6 mandatory gates**: dynamic dispatch, `#ifdef`/`#[cfg]` platform guards, fallback paths, frozen 47-symbol C ABI (`include/zwaan_engine.h`), Python `ctypes` (`zwaan/_native_abi.py` + `zwaan/native.py`), and Rust FFI (`rust/crates/zwaan-core/src/engine/ffi.rs`).

| Item | Dynamic Dispatch | `#ifdef` / `#[cfg]` Guard | Fallback Path | 47 C ABI (`zwaan_engine.h`) | Python `ctypes` | Rust FFI (`ffi.rs`) | Verdict |
|---|---|---|---|---|---|---|---|
| `engine/src/argus_abi_compat.cpp` + `include/argus_engine.h` | Exported only in legacy `libargus_*` | `-DZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON` (default `OFF`, `CMakeLists.txt:14,206`) | Transitional external callers | Not in `zwaan_engine.h` (forwards to it) | Not loaded (`native.py` loads `zwaan_native_engine`) | Only `Reference` mode (`ffi.rs:541-635`) | **`KEEP`** (defer removal to post-retirement gate per `zwaan-legacy-retirement-policy.md`) |
| `engine/src/llama_ref_{lifecycle,exec}.cpp` + `argus_cache/csrc/` | Built into separate oracle lib | `-DZWAAN_BUILD_REFERENCE=ON` (default `OFF`, `CMakeLists.txt:13,257`); `ARGUS_{CUDA,HIP,VULKAN,METAL}` | Differential correctness oracle | Implements legacy oracle path | Not loaded by default | `open_reference_from_path` (`engine/mod.rs:127`) | **`KEEP`** (until independent oracle replaces `#18`/retirement gate) |
| `zwaan_platform.h:796-808` Windows/macOS affinity | None | `#elif defined(_WIN32)` / `#else` | Returns `false` safely | Internal | N/A | N/A | **`KEEP`** (platform guards) |
| `zwaan_cpu_isa.cpp:438-453` TSan/MSVC/MinGW guards | Function pointer `fn()` | `ZWAAN_TSAN_ACTIVE`, `_WIN32`, `_MSC_VER` | Returns `false` safely | Internal | N/A | N/A | **`KEEP`** (required safety guards) |
| `hw_discovery/providers.rs:680` `nvidia-smi` fallback | Subprocess | Called when NVML absent or Windows (`gpu.rs:608`) | Primary Windows discovery path | N/A | N/A | Used by `hw_discovery` & `telemetry` | **`KEEP`** |
| `rust/.../vram_planner.rs` | None | None | Subprocess planner callers | N/A | N/A | Check all crate callers before deleting | **`CONSOLIDATE`** (delegate internals to `planner::adaptive`, keep pub API) |
| `ARGUS_VOC_DIR` (`command/mod.rs:543`), `ARGUS_RS_GPU_OPT` (`tuner/mod.rs:228`) | Env var | None | Active legacy env support | N/A | N/A | Active CLI/tuner paths | **`NEEDS_MEASUREMENT`** (add deprecation warning + Zwaan alias before removing) |
| `argus_routing` / `argus_voc` JSON aliases (`openai_validate.rs:38`, `chat_proxy.rs:556`) | HTTP JSON key | None | Back-compat for legacy clients | N/A | N/A | Active HTTP gateway | **`KEEP`** (until major API v2 deprecation) |
| `"ARGETRC\0"` magic (`zwaan_expert_cache_lfu.cpp:46`) | File magic | None | Calibration warm-start trace | N/A | N/A | N/A | **`KEEP`** (read both magic strings on any v2 bump) |
| `zwaan_native_abi_{exec,lifecycle}.cpp` (47 symbols) | `dlopen` / `LoadLibrary` / `ctypes` | `ZWAAN_API` dllexport/visibility | Core runtime ABI | **All 47 verified** (`rg -c "^ZWAAN_API " include/zwaan_engine.h` = 47) | `zwaan/native.py:276-298+` | `ffi.rs:313-635+` | **`KEEP`** (strictly frozen) |
| `zwaan_residency.cpp:47-49` `host_page_size()` | None (anon ns) | None | Direct `platform::page_size()` | Internal | N/A | N/A | **`SIMPLIFY`** (inline call site during refactor; no separate removal ticket needed) |

*(Outcome: **0 unblocked `REMOVE_CANDIDATE` items** — every transitional/legacy file has an active retirement gate, platform guard, oracle role, or external-caller compat contract.)*

---

## 5. Prioritized Consolidation Plan (Z10-B Safe, Zero-Patch, ABI-Preserving)

| Priority | Target | Files | Expected Benefit | ABI / GGML Impact |
|---|---|---|---|---|
| **P0** | Chained $O(N)$ prefix hash in `attach_cached_prefix` | `zwaan_paged_kv_share.cpp:453-543` | Drops $O(B^2 \cdot \text{bs})$ -> $O(N)$ for 2K–64K (`#39`) | Zero |
| **P0** | Reconcile `controller.rs` vs `zwaan_admission.h` thresholds & add C++ hysteresis | `controller.rs:93-121`, `zwaan_admission.h:135-170`, `planner/mod.rs:43-54` | Eliminates split-brain `CRITICAL`/`ELEVATED` oscillation | Zero |
| **P0** | Eliminate double NVML probe + cache sysfs hwmon path | `telemetry/gpu.rs:413-432`, `zwaan_platform.h:816-861` | -50% NVML init overhead; zero per-32-tok `opendir` spikes | Zero |
| **P1** | Split `engine/mod.rs` (1200L), `main.rs` (1000L), and 5 files `950–999L` | §1.1 table | Restores `<1000L` hard ceiling across entire repo | Zero |
| **P1** | Pre-allocate MoE split prefill scratch + sparse scatter (drop per-layer `ggml_init`/`gpu_tmp`) | `zwaan_moe_split_prefill.cpp:450-700` | Cuts per-layer CUDA alloc/free + 7 vector allocs | Zero |
| **P1** | Paged KV single-token delta `KQ_mask` fill + lazy LFU decay | `zwaan_qwen2_eval.cpp:564-668`, `zwaan_expert_cache_lfu.cpp:129-211` | Eliminates full mask fill on decode & $O(L\cdot E)$ decay | Zero |
| **P2** | Aho-Corasick/trie special-token split + `sample_logits` scratch reuse + `trie.rs` borrow | `zwaan_tokenizer.cpp:636-664`, `zwaan_sampling.cpp:252-358`, `trie.rs:145` | Cuts prompt/decode heap churn | Zero |
| **P2** | Extract `zwaan_checked_math.h` + sorted binary-search overlap helper | 7 files in §2.1, `zwaan_repack_loader.cpp:61`, `zwaan_residency.cpp:358` | Removes $O(R\cdot P)$ + 7 duplicate helpers | Zero |
| **P3** | Unify `vram_planner.rs` + `planner/adaptive.rs` + `zwaan_memory_estimate.cpp` contracts | §2.1 | Single source of truth for headroom/reserve math | Zero |
| **Research** | True block-table paged FlashAttention (`CROSS-REF-30-BLKTBL`) | Isolated research branch / upstream GGML | Eliminates dense `KQ_mask`, 4× fragmentation BW waste, compaction | Needs upstream/research branch |
