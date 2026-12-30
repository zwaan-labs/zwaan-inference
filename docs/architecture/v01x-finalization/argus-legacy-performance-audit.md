# ARGUS Legacy Performance Hypothesis Audit (Part A)

- **Baseline audited:** `origin/main` @ `bbc7204` (post-R0–R5).
- **Method:** Static source inspection, CMake/Cargo dependency inspection, and existing measured profiling logs (`docs/measurements/z6-final-report/`, `docs/research/z10a/06-roofline-and-bottleneck-analysis.md`, `docs/reports/john6666-beta6-feedback-investigation.md`).
- **Epistemic labels:** `[MEASURED]` physical host log · `[VERIFIED-SOURCE]` inspected on `bbc7204` · `[MODELED]` analytical bound · `[NOT TESTED]` unexecuted experiment.
- **Headline finding:** Deleting inactive ARGUS-era source files (`argus_cache/csrc/`, `llama_ref_*`, `argus.patch`) yields **`0.0%` inference speedup** because none are compiled into or linked by native builds. Measurable overhead in the current runtime comes from **specific active initialization, per-token policy/FFI, host-copy, and split-executor synchronization paths**, most of which are fixable inside `v0.1.x` without changing the C99 ABI or patching GGML.

---

## 1. Four-Tier Classification

### Tier 1 — Inactive Legacy Source Files (`0 ns` Runtime Cost)

Verified excluded from `ZWAAN_BUILD_REFERENCE=OFF` native builds (`engine/CMakeLists.txt:13-16,77,438-458`) and `MANIFEST.in:24-29` `[VERIFIED-SOURCE]`:

- `argus_cache/csrc/**` — `24` files, `9,157` LOC (reference CUDA/C++ kernels & headers).
- `engine/src/llama_ref_{internal.h,lifecycle.cpp,exec.cpp}` — `3` files, `1,724` LOC (reference `libllama` ABI adapter).
- `integrations/llama.cpp/{argus.patch,README.md}` — `2` files, `5,740` LOC.
- `tests/test_native_libargus.py` (`466` LOC), `10` legacy C++ tests (`2,652` LOC), `3` `tools/diff_diag/argus_*.cpp` (`702` LOC).
- Legacy scripts (`scripts/build_backend.sh`, `rocm_headless_bench.sh`, `p3_local_qwen4_verify.py`, `compare_kv_tiers.py`).

**Impact of deletion:** Zero runtime speedup, zero RSS change. Benefits are strictly repository hygiene, CI clarity, and license/provenance simplicity.

### Tier 2 — Compiled / Linked Legacy Surfaces in Rust Binaries (Binary Size & Cold-Path Micro-Cost)

Compiled into `zwaan-core` / `zwaand` / `zwaan-cli` even when running native in-process mode `[VERIFIED-SOURCE]`:

- `rust/crates/zwaand/src/{supervisor.rs,chat_proxy.rs}` (`2` files, `1,479` LOC) and `rust/crates/zwaan-core/src/command/{argv.rs,binary.rs,mod.rs}` (`3` files, `1,845` LOC): only active under explicit `--engine subprocess`.
- `rust/crates/zwaan-core/src/config/mod.rs:404` (`~/.argus_runtime` fallback), `lora.rs:233`, `p3_profiles.rs:5`: single `is_dir()` check at startup (`< 50 µs` `[MODELED]`).
- `rust/crates/zwaand/src/{openai.rs:48,openai_validate.rs:38,71,349,437,inprocess_http.rs:83}`: `"argus_routing"` JSON key alias check (negligible CPU; minor schema surface).
- `rust/crates/zwaan-core/src/vram_planner.rs` / `command/` legacy `ARGUS_*` env assembly: not executed in `native_plan.rs` (`plan_native_placement`).

**Impact:** Binary size & maintenance burden; negligible steady-state decode cost.

### Tier 3 — Active Runtime & Initialization Overheads (REAL)

| ID | Overhead | Verified Location (`bbc7204`) | Cost Evidence |
| --- | --- | --- | --- |
| **A1** | **Duplicate hardware/NVML probing & repeated `dlsym`** | `hw_discovery/providers.rs:386-435` calls `lib.get(...)` (`dlsym`) + `nvmlInit_v2`/`nvmlShutdown` on every poll (`~20–80 ms` driver init `[MODELED]`, D3cold-safe design). `zwaand/src/main.rs:158,193`, `inprocess.rs:569`, `scheduler/hardware.rs:55` call `collect_host_telemetry(true)` independently. C++ `zwaan_qwen2_create.cpp:619,684` runs `probe_ddr_thread_sweep()` and `probe_adaptive_hardware()` without reusing Rust's `DdrBandwidthCurve`. | `[MEASURED]` SM75 `hw_probe_ms = 15,460 ms` reported in John6666 cold startup (`docs/reports/john6666-beta6-feedback-investigation.md:41`); exact split vs PTX JIT `[NOT TESTED]`. |
| **A2** | **Triple scheduler init on MoE context creation** | `zwaan_qwen2_create_subsystems.cpp:146-180`: when `ExpertCache` + `op_offload=Auto` + `!cur_op_offload_`, context init runs `recreate_sched(true)` → full `n_ubatch` `build_graph` + `ggml_backend_sched_reserve` → `recreate_sched(false)` → second full `build_graph` + `reserve` solely to measure `measured_oo1_ws_delta_`. | `[VERIFIED-SOURCE]`; adds startup latency and temporary VRAM churn; wall-clock ms `[NOT TESTED]`. |
| **A3** | **Per-token `zwaan_effective_policy()` FFI & env sweep** | `zwaan_qwen2_eval.cpp:486` (`parity_trace_layers_enabled()` → `zwaan_qwen2_eval_helpers.cpp:363`) and `zwaan_qwen2_graph.cpp:481` copy an `864`-byte `zwaan_internal_policy_v1_t` (`zwaan_internal_policy_abi.h:365`) across C++/Rust. In `config_policy.rs:245`, when no Rust TLS policy is pushed (Python SDK & direct C99 callers), `zwaan_ec_policy_resolve_effective()` executes `resolve_internal_policy_from_process_env()` (~25+ `std::env::var` heap `String` lookups) on every monolithic decode step / graph build. | `[VERIFIED-SOURCE]`; affects monolithic decode & graph-build paths (not split decode steady loop). Cost in µs/tok `[NOT TESTED]`. |
| **A4** | **Per-token heap allocations & redundant host copies** | (a) `zwaan_qwen2_eval.cpp:229-233`: `PlanGuard` captures `std::function<void()>` every eval. (b) `zwaan_qwen2_eval_split.cpp:65,131,93-104,261-271`: allocates `std::vector<float> embd_row` every token (then double-copies into `h_embd_` at `zwaan_moe_split_exec.cpp:609`), allocates `prev_toks`, allocates `std::vector<uint32_t> slots`, and re-fills the full `n_kv` paged mask (split path lacks the `paged_delta` optimization present in `zwaan_qwen2_eval_helpers.cpp:156`). (c) `zwaan_moe_split_exec.cpp:757` & `zwaan_moe_split_hybrid.cpp:354`: `30–40×/tok` `memcpy(c_moe_in_->data, h_moe_in_)`. (d) `zwaan_moe_split_prefill.cpp:774`: uploads dense `[n_hits, n_tokens]` 90%-zero `hS` matrix + dense `mul_mat`. (e) Python `zwaan/native.py:702,769-781`: 6+ ctypes FFI calls/tok + rebuilds `(ctypes.c_int32 * len(history))` growing `O(T^2)` copy per token. | `[VERIFIED-SOURCE]`; `Gemma-4-26B` / `Qwen4-35B` exact CPU % `[NOT TESTED]`. |

### Tier 4 — Inherited Architectural Decisions

| Factor | Current Behavior (`bbc7204`) | Evidence / Impact |
| --- | --- | --- |
| **Per-layer CPU/GPU sync in split MoE** | `zwaan_moe_split_exec.cpp` / `zwaan_moe_split_hybrid.cpp` synchronize GPU after `pre_0` and each MoE layer. | `[MEASURED]` Z6.2 `nsys`: **`31.0 syncs/tok`** on `Gemma-4-26B` (`06-roofline:64`). |
| **Static subgraph `ggml_gallocr_alloc_graph` checks** | Called `~90–120×/tok` (`zwaan_moe_split_exec.cpp:635,727,760`, `zwaan_moe_split_hybrid.cpp:257,337,357`) on immutable pre-built graphs. | `[VERIFIED-SOURCE]`; CPU overhead `[NOT TESTED]`. |
| **Prefill↔decode `op_offload` scheduler rebuilds** | `zwaan_qwen2_eval.cpp:314` tears down and rebuilds `ggml_backend_sched_t` on flip (`recreate_sched`). Also interacts with P1-1a/b in Draft PR #131 (`#29`, `#126`). | `[MEASURED]` John6666 `Qwen4-35B`: `1.44s -> 4.41s` TTFT jump on `82 -> 121` split flip. |
| **Hardcoded ABI/SDK thread defaults** | `zwaan_native_abi_lifecycle.cpp:109-110` and `zwaan/native.py:444-446` default `n_threads = n_threads_batch = 4` (ignoring `physical_cores` and `0=auto`). | `[VERIFIED-SOURCE]`; hurts >4-core CPUs when Python/C99 callers omit `n_threads`. |
| **Zero native NUMA binding** | `ZwaanConfig.numa_policy` forwards only to legacy `llama-server --numa` (`command/argv.rs:209`); zero `mbind`/`set_mempolicy` calls in `engine/` `[VERIFIED-SOURCE]`. | No impact on 1-socket laptops; matters on multi-socket EPYC/Xeon `[NOT TESTED]`. |
| **`ExpertCache` mutexes in adaptive/meta mode** | `zwaan_expert_cache_lfu.cpp:183,197,220,294` acquires `promo_mu_` / `elastic_op_mu_` on promotion path when `meta_controller_enabled` or `adapt` is active; hit fast path (`lookup_and_acquire`) is already lock-free. | `[VERIFIED-SOURCE]`; uncontended fast path negligible unless worker thread competes. |
| **Dense `KQ_mask` in `PagedKvCache`** | Consequence of unmodified GGML `1579b02` zero-patch constraint (no indirect block-table FlashAttention kernel upstream). | `[MODELED]` `8–16 MiB` prefill mask vs `512 B` indirect block table (`#30`). |
| **Unwired `isolation_domain` over HTTP** | `zwaand/src/inprocess.rs` never populates `isolation_domain` from HTTP headers/auth, leaving Z7.4a Radix prefix cache at `0%` hit rate over HTTP. | `[VERIFIED-SOURCE]` (`Z10B-27`); gated on ABI/security approval. |

### Clean Areas Verified (No False Alarms)

- **Backend loader:** `ensure_ggml_backends_loaded()` uses `std::call_once` (`zwaan_backend_loader.h:404-406`).
- **Rust FFI symbol resolution:** `EngineSymbols::resolve()` resolves `47` `zwaan_*` symbols once at library load (`rust/crates/zwaan-core/src/engine/ffi.rs:537`).
- **CPU thermal probe:** `platform::cpu_package_temp_c()` already caches the `hwmon` fd (`zwaan_platform.h:817-893`).
- **Auto `op_offload` VRAM query:** `ggml_backend_dev_memory()` is already rate-limited to every 16 decode steps (`zwaan_qwen2_eval.cpp:276`).
- **Process `getenv` inside `engine/`:** Zero per-token `std::getenv` calls in `engine/src/` (only 3 Windows `CUDA_PATH`/`PATH` reads inside `zwaan_backend_loader.h:152,189,196` at load time).
- **Previously landed Z10-B fixes:** `fair_rr`, `O(B)` prefix hash, `4 MiB` PCIe/DDR probe, flat/non-SMT `poll=5`, lazy LFU decay, sampled victim scan, reusable `gpu_tmp_buf`, `ZWAAN_PLE_CONT=auto`, and `256×64B` shape buckets are already on `origin/main` (see [v01x-optimization-roadmap.md](v01x-optimization-roadmap.md)).

---

## 2. Nine-Axis Audit Matrix

| Audit Axis (Prompt Part A) | Legacy Overhead Present? | Verdict |
| --- | :---: | --- |
| 1. Dynamic library loading & symbol resolution | Yes (NVML `dlsym` per poll only) | Engine/GGML loaders clean (`call_once` / cached); cache NVML fn pointers (`O8`). |
| 2. Duplicate initialization & hardware probing | **Yes (A1, A2)** | High-ROI startup fix: reuse Rust DDR curve, eliminate triple MoE `recreate_sched` (`O2`, `O3`). |
| 3. Buffer allocation, ownership & unnecessary copies | **Yes (A4)** | Persistent split-decode buffers, `c_moe_in_` alias, sparse `hS` scatter, zero-copy Python history (`O1`, `O5`, `O6`). |
| 4. CPU/GPU synchronization & scheduler transitions | **Yes (Tier 4)** | `31 syncs/tok` inherent to split-tier; avoid spurious `oo=0↔1` `recreate_sched` flips (`PR #131`). |
| 5. Expert placement, mmap, repacking & cache policies | Partial | `repack=1` default-OFF (saves 11.96 GiB anon dup); meta-mode locks minor (`O11`). |
| 6. Per-token FFI, config, telemetry & locking overhead | **Yes (A3, A4e)** | Cache resolved policy per context (`O1`); eliminate Python `O(T^2)` `recent_tokens` copy (`O4`). |
| 7. Redundant graph construction & workspace reservation | **Yes (A2, Tier 4)** | Skip redundant `ggml_gallocr_alloc_graph` on immutable subgraphs (`O7`) + triple init (`O3`). |
| 8. Legacy subprocess & fallback paths | Inactive in default mode | Zero cost in `inprocess`; code-size/maintenance only until `L3` retirement. |
| 9. CPU thread pools, NUMA, affinity & mem bandwidth | Partial | Default `n_threads=4` caps >4C CPUs in ABI/SDK (`O9`); native NUMA unimplemented (`O12`, `v0.1.x` low prio for 1-socket). |

---

## 3. Controlled A/B Experiment Designs (`DESIGNED — NOT EXECUTED`)

All experiments follow the attributed `nootxlm` protocol (`A,B,A,B,A,B`, `6` alternating runs), `/proc/self/io` `read_bytes` + `mincore` + thermal gating (`T_start <= 70 °C`, abort `>= 92 °C`), and unmodified GGML `1579b02`. Run **only after** thermal maintenance / Colab approval.

| Exp | Hypothesis Isolated | Arm A (Baseline) | Arm B (Isolated Change) | Primary Metric | Guardrail / Falsification |
| --- | --- | --- | --- | --- | --- |
| **Exp 1** | Inactive ARGUS tree deletion has `0%` runtime effect | Native build at `bbc7204` (`ZWAAN_BUILD_REFERENCE=OFF`) | Same build after `L2` deletion of `argus_cache/csrc/`, `llama_ref_*`, `argus.patch` | Decode tok/s, TTFT, RSS | Falsified if `\|Δ\| > 1.0%` outside noise (confirms zero hidden link). |
| **Exp 2** | **A3** per-token `zwaan_effective_policy()` env sweep adds latency for Python/C99 callers | `bbc7204` monolithic decode (no TLS policy pushed) | Context-cached `zwaan_internal_policy_v1_t` (re-read only on explicit push/epoch change) | Host eval overhead (`µs/tok`), `n_ctx=512` `Qwen2.5-0.5B` & `Qwen4-35B` | Falsified if `Δ < 20 µs/tok` on CPU & GPU; verify TLS override parity tests pass. |
| **Exp 3** | **A1/A2** startup probing & triple `recreate_sched` dominate native load time | `bbc7204` `zwaan_context_create` on `Gemma-4-26B` / `Qwen4-35B` | Reuse Rust DDR curve + cached `oo=1` delta estimate / single sched build | `context_create_ms`, `hw_probe_ms`, peak VRAM | Falsified if `context_create_ms` drops `< 10%`; verify `measured_oo1_ws_delta_` admission safety unchanged. |
| **Exp 4** | **A4** split-decode heap allocs, `paged_delta` gap & `c_moe_in_` memcpy add CPU overhead | `bbc7204` split decode (`paged_kv=true`, `ctx=8192/32768`) | Persistent `embd_row`→`h_embd_` direct dequant, `paged_delta` mask, zero-copy `c_moe_in_` alias, no `std::function` `PlanGuard` | `partition_us + cpu_overhead_us/tok`, `p99` ITL | Falsified if `Δ < 0.2 ms/tok` at `8K/32K`; verify bit-exact logits (`0.000e+00`). |
| **Exp 5** | **A4e** Python `O(T^2)` `recent_tokens` ctypes copy slows long Python SDK generation | `zwaan/native.py` `generate_tokens_stream` (`max_tokens=1024`) | Reusable ctypes buffer + skip `recent_tokens` when penalties inactive (`repeat_penalty==1, freq==0, pres==0`) | Host overhead ms/tok vs `max_tokens` (`64, 256, 1024`) | Falsified if Python overhead `< 0.1 ms/tok` at `T=1024`. |
| **Exp 6** | **Tier 4** `ggml_gallocr_alloc_graph` & `oo=0↔1` PR #131 flip impact | `bbc7204` (`n_threads=4`, `Qwen4-35B` `n_ctx=512/2048`) | PR #131 (`pageable` H2D) + skip redundant `gallocr_alloc` on immutable split graphs | TTFT (`1.44s` vs `4.41s`), split flips, `decode_sched_splits` | Verify `Qwen4` stays stably on `cost_model_keep_cpu` and zero VRAM leaks (`memcheck`). |

### Final Performance Campaign — Four Preserved Comparison Points (`[NOT TESTED]`)

No performance gains are claimed prior to physical measurement. Execute the matched alternating benchmark protocol (`Exp 1–Exp 6`, isolating individual optimization effects where practical, identical GGML `1579b02`, thermal gate active) across these four exact comparison points:

1. **Baseline 1 — Pre-Rust-first:** `47b6b09d337108d98f1809a2376b7f69c3948a51` (last commit on `main` before PR `#119` R0–R1; engine tree identical to `v0.1.1-alpha.1` `852d269`).
2. **Baseline 2 — Post-Rust-first, pre-legacy-retirement:** `bbc7204` (R5b completion, PR `#132`; last engine commit before `L1–L2` PR `#136`).
3. **Point 3 — Final optimized Zwaan:** Post-PR `#138` (`8026192`: `O2–O4`, non-overlapping `O6–O7`, `ExpertCache` race fix) + merged PR `#131` (`7f81b36`) + deferred `O3` DDR bandwidth curve bridge, `O5` split-decode optimizations, and `#134`/`#127`/`#34` fixes.
4. **Point 4 — Independent `llama.cpp` oracle:** Unmodified upstream `llama.cpp` pinned at `1579b02545274244eb159d204218d8dfab37baf0` (zero patches).
