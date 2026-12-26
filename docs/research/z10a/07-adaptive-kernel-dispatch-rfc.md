# Z10-A.4 — RFC: Hardware- & Workload-Adaptive Kernel Dispatch

- **Status:** Draft RFC (`Z10-A` research track — **NO production code edits**)
- **Base commit:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`wt-zwaan-z10a-research`)
- **Hard invariants:**
  1. **Frozen `47` `T zwaan_*` public C ABI symbols** (`docs/measurements/z6-final-report/provenance/abi_symbols_47.txt`) — **0 new exported symbols** and **0 POD struct changes** inside `ZWAAN_ENGINE_ABI_VERSION == 1`.
  2. **`ZERO_LIBLLAMA`** and **`ZERO_LIBGOMP`** across shipping runtime and CPU plugins.
  3. **No new permanent patches to GGML substrate `1579b02545274244eb159d204218d8dfab37baf0`** (CUDA substrate cache & local Z6–Z7 builds are unpatched; CPU CI/release workflows + `scripts/build_backend.sh:162` already apply `engine/patches/ggml-cpu-q40-repack-pr33386.patch`). Every additional optimization requiring a GGML source change is explicitly placed in **Lane B (isolated research patch branch)** or **Lane C (upstream `ggml-org/llama.cpp` PR)**.
  4. **Zero machine-specific hardcoding:** All selection predicates consume live discovered capabilities and bounded measurements — never GPU model names or laptop-specific constants.

---

## 1. Three-Lane Change Boundary (What Works Outside GGML vs Upstream)

| Lane | Scope | Ships in Zwaan Prod? | Examples in This RFC |
|---|---|---|---|
| **Lane A — Outside GGML** (`engine/src/`, `engine/include_internal/`, `rust/crates/zwaan-core/`) | Runtime dispatch, probes, affinity, pool params, graph-shape buckets, pre-checks, precision/FA/KV gates, planner alignment | **YES** (0 ABI symbols, 0 GGML patches) | `#29` unified PCIe H2D/D2H probe; `#33` dynamic SMT cap / flat-CPU poll / `workers[0]` affinity / Win >64 CPU; `#34` graph-bucket tuning & warmup policy; `#35`/`#36` caller-side guardrails; `#69` Windows `desktop_session` + CUDA 13.x DLL diagnostics; cross-platform UMA/Metal/Vulkan/ROCm predicates |
| **Lane B — Isolated Research Branch** (`scratch/wt-ggml-*`, never merged to `main`) | Experimental GGML kernel/allocator changes to gather controlled A/B & `ptxas` evidence | **NO** (research-only) | `#33` PGO/LTO `ggml-cpu` A/B & shared-act-quant; `#34` bounded `cudaEventQuery` deadline (Basalt); `#35` `T_C_VKQ = float` (`GGML_PREC_F32`); `#36` tail-zero in `quantize_mmq_q8_1` / predicated final-K load; `#69 L6` MSVC `/arch:AVX2` `ggml_v_expf` |
| **Lane C — Upstream `ggml-org/llama.cpp` PR** | Verified defects or broadly valuable primitives submitted upstream; adopted on future substrate rebase | **Post-rebase only** | `#33` barrier cache-line padding & gated `cond_broadcast`; `#35` `GGML_PREC_F32` contract in `fattn-mma-f16.cuh`; `#36` zero-launch `src1_q8_1_padding` fix; `#69 L6` MSVC `expf` vector guard; `#30` true block-table paged-attn kernel |

---

## 2. Architecture: Unified Dispatch Pipeline (`0` New C ABI Symbols)

```mermaid
flowchart TD
    HW["Live HW Discovery (Rust + C++): ISA, Core Topo, L3, UMA, GPU Arch, Driver, Link, Thermal"]
    WL["Workload Descriptor: ModelArchDesc, Quant Types, head_dim, MoE/Hybrid/PLE, n_tokens, n_ctx, n_seq_max, quality_mode"]
    POL["Policy & Safety Gates: Explicit User Flags > Quality Guardrails > Safety Floors > Autotune Profile (08-RFC)"]
    DISP["Adaptive Kernel & Path Dispatcher (Lane A)"]
    CPU["CPU Variant + Pool Policy (ISA plugin, SMT/poll, affinity, repack gate)"]
    GPU["GPU Graph & Op Policy (FA, KV dtype, Graph buckets, mmq/cuBLAS, overlap)"]
    HETER["Heterogeneous Split Policy (MoESplit / Hybrid / PLE / UMA zero-copy)"]
    FALL["Deterministic Safe Fallback (monolithic / f16 / graphs-safe / scalar)"]

    HW --> DISP
    WL --> DISP
    POL --> DISP
    DISP --> CPU
    DISP --> GPU
    DISP --> HETER
    CPU --> FALL
    GPU --> FALL
    HETER --> FALL
```

**Single source of truth:** Rust `zwaan-core::planner` emits the *placement* decision (`FullGpu`, `PartialGpu`, `HeteroMoe`, `CpuOnly`, `ctx`, `kv_type`, `threads`, `vram_reserve`), while C++ `engine/` executes the *micro-architectural kernel dispatch* against live post-init VRAM, execution-verified ISA, and dynamic batch shapes — both sharing the same `HardwareCapabilityKey` contract and fail-closed rules.

---

## 3. Lane A & B Workstream Specifications

### 3.1 `#29` — Active PCIe H2D/D2H + Pageable Probe Unification

**Verified code reality (`6c909ff7`):**
- `rust/crates/zwaan-core/src/hw_discovery/gpu.rs:162-169` has **only** theoretical `estimate_pcie_bw_gbs()` (`82%` efficiency factor) + manual `--pcie-h2d-gbs`.
- `engine/include_internal/zwaan_adaptive_exec.h:206-242` **already implements** a bounded **pinned H2D-only** 16 MiB probe (`1` warmup + ≤`5` samples, `150 ms` budget after ≥`3` samples) — **only** when `op_offload_mode == Auto` and `cpu_exp_bytes > 0` — plus a fixed `32 MiB` ST DDR probe (`:244-267`). Neither D2H nor pageable transfers are probed, and measurements stay isolated inside C++.

**Dispatch design (Lane A):**
1. **Expand `probe_adaptive_hardware()` (`zwaan_adaptive_exec.h`):**
   - Add **pinned D2H** (`16 MiB`), **pageable H2D** (`4 MiB`), **pageable D2H** (`4 MiB`), and **small-packet latency** (`4 KiB` / `64 KiB` round-trip, since blocking 4 KiB copies are driver-round-trip bound: `7.37–8.17 µs` on SM86!) alongside existing `16 MiB` pinned H2D.
   - Skip PCIe probes entirely when `is_unified_memory == true` (UMA: report `xfer_ms = 0`, `probe_skipped = "uma"`).
   - Size C++ DDR read probe dynamically from discovered L3 (`16× L3`, clamped `64..256 MiB` — matching Rust `bandwidth.rs:45-64`) using physical-core threads so `>= 32 MiB` L3 CPUs (X3D/EPYC) never measure L3 instead of DRAM!
   - Guard total probe budget to `<= 250 ms` (`<= 150 ms` PCIe + `<= 100 ms` DDR/latency) with median + relative IQR (`summarize_probe_samples`, already implemented at `:78-100`).
2. **Bridge Rust planner ↔ C++ probe (0 new ABI symbols):**
   - Expose probe mode in `zwaan plan --adaptive --probe-pcie` by calling an internal Rust helper or lightweight helper binary / existing engine init JSON metadata (`zwaan_context_get_telemetry` already exists; or standalone `zwaan-probe` helper invoked only on explicit `--probe-pcie` opt-in).
   - Never run a blocking PCIe probe on D3cold-suspended dGPUs (`#20` Optimus guard: `runtime_status == "suspended"` without `--allow-wake`!).
3. **Failure fallback:** Probe failure, timeout, or `rel_iqr > 0.35` falls back deterministically to `estimate_pcie_bw_gbs()` with `pcie_bw_measured = false` and widens `estimate_op_offload()` switching margin (already capped `[5%, 25%]` at `zwaan_adaptive_exec.h:164`).

### 3.2 `#33` — CPU ISA, Thread Pool, Affinity & PGO/LTO Dispatch

| Sub-Item | Lane | Concrete Dispatch Change | Safety / Fallback |
|---|---|---|---|
| **Extended ISA selection** (`AVX-512 BF16`, `AMX`, `SVE`) | A | Extend `zwaan_cpu_isa.cpp` (`SIGILL`/SEH) + `hw_discovery/isa.rs` (`OSXSAVE+XCR0` bits 17–18 for AMX, `AT_HWCAP_SVE` + `PR_SVE_GET_VL`). Only enable `AMX` when `n_tokens >= 16` prefill and OS permits `ARCH_REQ_XCOMP_PERM`. Keep `zwaan_cpu_isa.h:52-54` gating `CPU_REPACK` | If `exec_verified == false` (MinGW/TSan) or trap fires (`cpuid_lied=true`), fall back cleanly to verified subset (`avx2`/`haswell`/`x64`) |
| **Dynamic SMT cap (`phys < n < logical`)** | A | In `zwaan_cpu_threadpool.h:55`, replace `eff_n >= topo.logical_cores` with: (a) if `topo.logical_cores > topo.physical_cores` (SMT host) and `eff_n > topo.physical_cores`, set `poll=0` (or cap auto decode threads to `p_core_ids.size()`); (b) if `topo.logical_cores == topo.physical_cores` (**flat / non-SMT**), keep `poll=5` unless autotune profile proves `poll=0` wins | Explicit `ZWAAN_CPU_TP_POLL` env var always overrides |
| **`workers[0]` affinity persistence** | A | Re-apply `p_core_ids` affinity on the active decode-owner thread (`workers[0]`) after `clear_numa_thread_affinity()` or sequential thread migration, guarded by `sched_getaffinity` intersection | Safe no-op (`false`) if cgroup restricts CPUs or OS lacks pinning |
| **Windows `>64` CPU & Group ≥1** | A | Replace `gm.Group == 0` filter and `SetThreadAffinityMask` (`zwaan_platform.h:717,799-804`, `affinity.rs:42-59`) with iterating `GroupCount` and `SetThreadGroupAffinity` | Preserve Group 0 fallback on legacy Win32 |
| **macOS QoS scheduling** | A | Keep hard affinity returning `false` on Darwin (`zwaan_platform.h:805-808`); set `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)` on decode owner and `QOS_CLASS_UTILITY` on `ExpertCache` promoter thread | Non-fatal hint; ignored if call fails |
| **`cond_broadcast` & cache-line padding** | C | Upstream PR to `ggml-cpu`: `alignas(64)` on `stop`/`pause`/`abort` barrier state; suppress `cond_broadcast` when parked-waiter count is `0` | Zero Zwaan substrate patch |
| **PGO / LTO evaluation** | B | Isolated CMake/Cargo build matrix: baseline Release vs `-flto=thin` vs `-fprofile-generate/-use` (trained on disjoint prompt corpus) vs MSVC `/LTCG`. Require `>= 3%` repeatable median win on `Gemma-4-26B` + `OLMoE cpu` with bit-exact parity and acceptable CI build time | Default OFF until measured `[NOT_RUN]` |
| **Shared activation quant / VNNI-VBMI** | B / C | Isolated `ggml-cpu` A/B comparing shared `Q8_K`/`Q8_0` input quant across active MoE experts (`k=8`) vs current per-op quant | Production stays unpatched `1579b02` |

### 3.3 `#34` — Dynamic-Shape CUDA Graph Bucketization & Warmup Policy

**Verified code reality (`6c909ff7`):** `zwaan_qwen2_create.cpp:672-675` + `zwaan_qwen2_graph.cpp:152-226` already implement a `256`-slot LRU `graph_meta_buf_` (`kGraphBucketSlots = 256`, `kGraphBucketStride = 64 B`) to separate `first_node_ptr` keys and track `graph_bucket_wraparounds_`. Still open: dynamic `n_tokens`/`n_kv`/`n_seq_max` continuous-batching `cudaErrorGraphExecUpdateFailure (910)` re-captures and `~4–14 ms` first-call cuBLAS/VMM prefill warmup (`G3P_FINAL_REPORT.md:215-230`).

**Dispatch policy (Lane A, plus Lane B):**
1. **Shape-bucketed graph keys (Lane A):** Canonicalize dynamic batch shapes into bounded buckets (`n_tokens ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}`, `n_kv` rounded to `256`-row FA alignment matching `zwaan_qwen2_create.cpp:226-229`) *only* where padding overhead is `<5%` or mask hides tail slots — avoiding `256`-slot LRU wraparound thrash under continuous batching.
2. **Adaptive error-910 circuit breaker (Lane A):** Monitor `graph_bucket_wraparounds_` and per-step latency spikes; if mixed-batch (`enable_mixed_batch=true`) triggers repeated re-captures (e.g., `>3` in `64` steps), automatically drop to staged prefill/decode fallback (`enable_mixed_batch=false`, already supported per `z7-architecture-contracts.md:183`).
3. **`GGML_CUDA_GRAPH_OPT` gating (Lane A):** Default **OFF** on GPUs with `< 64` SMs (measured `-3.1%..-3.7%` regression on 20-SM RTX 3050 Ti, `G3P_FINAL_REPORT.md:137`); eligible for bounded autotuning (08-RFC) only when `n_SM >= 64` `[HYPOTHESIS — NOT_RUN]`.
4. **Opt-in warmup & cold `token_embd` pre-touch (Lane A):** Expose opt-in `warmup_prefill` (single dummy `n_tokens=16` pass paying the `4–14 ms` cuBLAS/VMM init at load time for latency-critical `zwaand`, OFF for single-shot CLI) and evaluate batched `madvise(MADV_WILLNEED)` on unique prompt `token_embd` rows before `dequant_tokens_to_host()` (`G3P_FINAL_REPORT.md:274`).
5. **Bounded `cudaEventQuery` wait deadlines (Lane B/C):** Basalt-inspired non-spinning wait deadline avoids 100% CPU core spin inside `cudaEventSynchronize` during long prefill/mixed-split stalls — requires isolated GGML research branch (zero permanent patch).

### 3.4 `#35`, `#36`, `CROSS-REF-FA-OFF` & `CROSS-REF-30-BLKTBL` — Precision & Sanitizer Guardrails

| Issue | Lane | Dispatch / Guardrail Rule | Evidence & Verification |
|---|---|---|---|
| **`#35` `fattn-mma-f16` `VKQ_C` FP16 accum** | A (guard) / B+C (kernel) | **Lane A:** When a caller requires strict cross-offset reproducibility on SM75/SM86 (`quality_mode="strict_f32_acc"`), bypass CUDA `MMA_F16` FA → use `STD` (`0..1.192e-7`) or warn when contiguous seqs cross 8-row/16-row tiles (`perm_tile=16 -> 1.490e-8`, `ggml-fattn-fp16acc/README.md:116-133`). **Lane B/C:** Isolated `T_C_VKQ = float` template when `ggml_prec_get_acc(dst) == GGML_PREC_F32`; report `ptxas -v` regs, SMEM, occupancy, VRAM, and tok/s across SM75/SM86/L4/A100 | Standalone `repro_ggml_fattn_row_offset.cpp` + `repro_tile_aligned_kv.cpp` (`0` Zwaan deps) |
| **`CROSS-REF-FA-OFF` (`Z77-FAOFF-01`)** | A / C | `B_matched_prefix_fa_off` (`flash_attn=false` with hole `16..18`) drifted `15/16` (`max_abs=0.4457`, `kl=0.00238`) vs `FA=ON` exact `0.00000000` (`z7-final-report/REPORT.md:108-112,117`). **Lane A rule:** Never silently disable `FA` on paged-KV prefix-reuse sessions; if caller forces `flash_attn=false` with paged KV holes, emit diagnostic warning and include `fa_active` in `StateCompatDescriptor` (already present) | Re-verify after `z77-fix` `phase2_audit.md` completes |
| **`#36` MMQ `src1_q8_1_padding` `initcheck`** | B / C | **Do NOT** insert naive `cudaMemsetAsync` (`+2.42%..+10.27%` regression rejected, `ggml-mmq-initcheck/README.md:54-64`). **Lane B/C:** Zero-extra-launch fix — zero tail lanes inside `quantize_mmq_q8_1` (threads past `ncols_y` write `0` into `src1_q8_1_padding`) OR predicate `tile_y` final-K load; also test MoE `ids` path (note Z6 `olmoe` inherited `30,064 Q2_K` initcheck errors, `REPORT.md:202`) | Gate: `compute-sanitizer --tool initcheck` `0 errors` + A/B `<= 0.5%` latency delta |
| **`CROSS-REF-30-BLKTBL` Paged Attn** | A / C | Add internal capability bit `supports_block_table_fa` (default `false` on `1579b02`): use slab-row scatter + dense `KQ_mask` today; route to true indirect block-table FA kernel only when backend/GGML exposes it and fragmentation overhead measurably exceeds scatter cost (`Z7.2` `c=4`: `-1.7%` unfragmented!) | Benchmark `c=1/4/8/16/32` fragmented workloads before switching |

### 3.5 `#69` — Windows Platform & MSVC `expf` Dispatch

1. **`#69 L6` MSVC `/arch:AVX2` scalar CRT `expf` (Lane B/C):** Compile a minimal isolated probe checking `__AVX2__`, `__FMA__`, `__SSE2__`, and assembly of `ggml_v_expf` under MSVC `/arch:AVX2` vs GCC `-O3 -march=haswell`. Run a layer-by-layer hidden-state dump (Linux GCC vs Windows MSVC, identical GGUF + greedy) to pinpoint the exact first-divergent op/layer. Prepare upstream `ggml-cpu` PR adding explicit `_M_AMD64 && __AVX2__` vector math dispatch if confirmed.
2. **`#69` `desktop_session` bug (Lane A):** Fix `rust/crates/zwaan-core/src/hw_discovery/mod.rs:640-642` so Windows checks interactive desktop session (`GetSystemMetrics` / `ProcessIdToSessionId > 0`, not X11/Wayland env vars!) → applies `512 MiB` VRAM reserve instead of `256 MiB` when WDDM desktop compositor shares VRAM.
3. **`#69` CUDA 13.x DLL diagnostics (Lane A):** Extend `zwaan_backend_loader.h:73-95`, `zwaan/native.py:131-160`, and `tools/packaging/build_windows_zip.py:78-157` to probe both `*_12.dll` and `*_13.dll` (`bin\x64`) and emit explicit side-by-side toolkit guidance when mismatched.

---

## 4. Cross-Platform Dispatch & Anti-Overfitting Design

| Hardware Predicate | Dispatched Execution & Kernel Profile | Prohibited Assumption |
|---|---|---|
| `backend == Cuda && !is_unified_memory` | `FullGpuResident` / `PartialGpuOffload` / `MoESplit*`; `FA=ON`; CUDA Graphs ON; `GRAPH_OPT` gated on `n_SM >= 64` & autotune; active H2D/D2H probe; `pre` vs `post` CUDA-init VRAM reconciliation (`-85..-88 MiB` measured dynamically) | Never assume `20 SMs`, `4 GB VRAM`, `Gen3 x4`, or `87.9 MiB` fixed init delta |
| `backend == Metal && is_unified_memory` | Zero-copy unified buffers (`xfer_ms = 0`); skip `ExpertCache` PCIe promoter; Darwin QoS (`USER_INTERACTIVE` / `UTILITY`); `memorystatus` pressure guard | Never sum `free_ram + free_vram`; never pin CPU core IDs |
| `backend == Rocm` | Discrete: mirror CUDA predicates (gate `HIP` graphs + `wave32`/`wave64` arch check via autotune). APU (`mem_info_gtt_total > 0`): treat as UMA zero-copy | Never assume NVIDIA warp=32 or `SM` counts |
| `backend == Vulkan` | Cross-vendor ICD fallback (`Intel Arc/iGPU`, non-ROCm AMD); verify `fp16`, `coopmat`, `GGML_PREC_F32` (supported in `ggml-vulkan.cpp:9501`) & buffer-size limits | Never assume `FA` or `Q4_0` KV works without `supports_op` check |
| `backend == CpuOnly` | `GGML_CPU_ALL_VARIANTS` execution-verified plugin; `n_threads = ddr_optimal_threads`; SMT-aware `poll` (`5` flat/phys, `0` SMT-oversub); `CPU_REPACK` OFF unless RAM floor + `MADV_COLD` + A2 gate passes | Never assume `n_threads == 4` (`engine/types.rs:301-302` hardcoded `4/8` debt!) |

---

## 5. Failure Modes, Rollback & Verification Plan

- **Rollback invariant:** Every Lane A adaptive heuristic MUST have an explicit disable env/flag (`--no-adaptive-dispatch` / per-feature opt-out) reverting to deterministic canonical defaults (`f16` KV, `FA=ON`, `CPU_REPACK=OFF`, `GRAPH_OPT=OFF`, `poll=5` or `0` if SMT-oversub, monolithic fallback on split failure).
- **Explicit user overrides always win:** Never silently alter `num_ctx`, `n_gpu_layers`, `kv_cache_type`, `threads`, `flash_attn`, or `vram_reserve_mib`.
- **Verification gates before merging any Lane A PR:**
  1. `diff -u` on `nm -D` exports == **`EXACT_47_MATCH`** vs `abi_symbols_47.txt`; `ldd` / `/proc/<pid>/maps` confirms `ZERO_LIBLLAMA` & `ZERO_LIBGOMP`.
  2. Unit tests for synthetic tiers (`4–80 GB` discrete, UMA, CPU-only, flat non-SMT, `>64` CPU Win32 mocks, D3cold, `cpuid_lied=true` trap recovery).
  3. Matched `nootxlm` A/B + numerical parity (`max_abs=0.0` for deterministic pool/bucket changes; `cos >= 0.999` + KL/PPL for quant/math changes).
  4. `ASan+UBSan+LSan` on C++ units + `compute-sanitizer --tool memcheck/racecheck` on GPU graph/bucket changes (plus `initcheck` tracking `#36`).
