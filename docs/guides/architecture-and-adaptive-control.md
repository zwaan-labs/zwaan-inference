# Architecture, Adaptive Control & Execution Guide (Z10-B.7 Items #2, #11, #12)

> **Source baseline:** `e5c3b3f` (post-Z10-B.6 `61c1824` measurements preserved below; `0.1.0-beta.5` line; `47/47` frozen `T zwaan_*` C ABI v1 exports, `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`).  
> **GGML patch honesty (`D-04`):** Z8/Z9/Z10-B/Z10-F added **0** new GGML patches. Pre-existing `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (`SHA-256 9b1f8482...`) remains **`INTERIM_RETAINED`** across 6 CPU CI/release workflows + `scripts/build_backend.sh:162`, now marked **`REMOVAL_CANDIDATE` across BOTH MoE and dense CPU (`Q4_0`/`Q4_K`)** pending owner approval of [`../plans/z10f-pr33386-removal-plan.md`](../plans/z10f-pr33386-removal-plan.md).

---

## 1. 4-Layer Decoupled Architecture (`D-10`)

Zwaan treats **GGML as a reusable compute substrate, not the authority over execution architecture**. Original model files are always opened read-only and never mutated.

```mermaid
flowchart LR
    S["1. Model Serialization\n(GGUF v2/v3 verified;\nSafeTensors standalone loader)"]
    Q["2. Quantization Representation\n(canonical dtype & block semantics;\nstrict weight vs KV vs compute)"]
    L["3. Internal Tensor Layout\n(read-only HW-adaptive:\nZwaanBlockQ4_0x8, GGML repack opt-in)"]
    E["4. Execution Strategy\n(dispatch, thread pool, P3/MoE,\nKV placement, transfer amortization)"]
    G["GGML Substrate (1579b02)\n(unmodified target; interim pr33386\non CPU CI until D-04 clears)"]
    Z["Zwaan-Owned Paths\n(native Q4_0 AVX2/AVX-512/VNNI,\nautotuner, adaptive control)"]

    S --> Q --> L --> E
    E --> G
    E --> Z
```

| Layer | Current Modules (`61c1824`) | Verification Label |
| --- | --- | --- |
| **1. Serialization** | `zwaan_gguf_{loader,shards,kv,digest}.cpp` (GGUF v2/v3, `split.*`, `quantize.imatrix.*`, `pread_exact` no-RSS digest); `zwaan_safetensors_loader.cpp` (wired in `engine/CMakeLists.txt`, Z10-B.3) | GGUF: `VERIFIED_REAL_MODEL` (`18/18` local files); SafeTensors: `VERIFIED_SYNTHETIC` (runner wiring pending) |
| **2. Quant Representation** | `zwaan_quant_caps.{h,cpp}`, `zwaan_kv_policy.h` (anti-amplification fail-closed; zero silent dequant-to-F16/F32) | 13 on-disk dtypes: `VERIFIED_REAL_MODEL`; `MXFP4` (`39`): `VERIFIED_SYNTHETIC` (`mul_mat_id` unprobed); `NVFP4`/`F8_E4M3`: fail-closed |
| **3. Internal Tensor Layout** | `zwaan_weight_loader.cpp`, `zwaan_repack_loader.cpp` (`ZWAAN_CPU_REPACK` default OFF; `native`/`zwaan`/`2` opts into `ZwaanBlockQ4_0x8` / `ZwaanBlockQ4_Kx8`), `zwaan_native_q40*.cpp`, `zwaan_native_q4k*.cpp` | `Q4_0x8` (`olmoe_q40` `48.64`/`55.04 dec`, dense `4096×4864 N=32` `493.87` vs `323.28 GF` `1.53×`, `unmod` `328.37` vs `196.81 GF` `1.67×`, real dense CPU bit-exact) & `Q4_Kx8` (`olmoe_q4km` `104.89/42.14` `no_ec`, `108.18/42.43` `ec256`, unmod `107.40/42.18` & `107.37/41.79`, `77e4d280e5e8412f`) beat `off`/`ggml_repack`/`pr33386` on Colab SM75/AVX-512; `pr33386` stays `INTERIM_RETAINED` (`REMOVAL_CANDIDATE` for both MoE & dense CPU `Q4_0`/`Q4_K`) |
| **4. Execution Strategy** | `zwaan_arch_*.cpp`, `zwaan_qwen2_{graph,layer_major}.cpp`, `zwaan_moe_split_*.cpp`, `zwaan_moe_streamer.cpp`, `zwaan_kernel_dispatch.cpp`, `zwaan_autotune.cpp`, `zwaan_cpu_threadpool.h` | Core graphs: `VERIFIED_REAL_MODEL` (9 families); dispatch/autotune/thread-pool: `VERIFIED_SYNTHETIC` (`cpu_threadpool 79/0`, `z10b_kernels 69/0`, `z10b_d04_d10 36/0`) |

---

## 2. Single Closed-Loop Control Hierarchy (`D-02` + `D-11`)

Zwaan enforces **one authoritative closed-loop hierarchy** across Rust and C++ — zero competing control loops:

```mermaid
flowchart TD
    TEL["Telemetry & Live Probes\n(zwaan.hw_probe.v1, NVML single-pass,\nPSI/zram/cgroup/commit, cached hwmon fd)"]
    CTRL["ClosedLoopController (Rust)\nadaptive_control/{controller,sequence}.rs\n+ safety_floor.rs + scheduler/policy.rs"]
    RES["ResidencyController (C++)\nzwaan_admission.h + zwaan_residency.cpp\n+ zwaan_sequence_boundary.h"]
    META["MetaAdaptiveExpertController (Z10B-01b)\n9 policies, 7 params, ZERO per-token allocs\n(meta_controller_enabled=false default)"]
    ACT["6 OS-Safe Admission Actions\nProceed | LowerMemory | TrimCaches |\nDefer | ReclaimEngine | Reject"]

    TEL --> CTRL
    TEL --> RES
    CTRL -->|"1:1 thresholds\n(zwaan.d11_boundary.v1)"| RES
    CTRL --> ACT
    RES --> ACT
    RES --> META
```

- **Shared `Z10B-05` thresholds (1:1 Rust/C++):** PSI `some/full` elevated enter/exit `15/10` & `5/3`; critical enter/exit `35/15` & `15/5`; reserve elevated enter/exit `1.25x`/`1.50x`, critical exit `1.25x`; `DEFAULT_FILE_RESIDENCY_FRAC=0.85` (live `mincore()` overrides when measured).
- **`D-11` sequence-aware safety (`zwaan.d11_boundary.v1`):**
  - **8 sequence factors:** residual pressure, RAM/VRAM/swap/compressed-memory trends, load/unload history, allocator fragmentation (`keep = 1.0 - clamp(frag,0,1)*0.5` haircut), file-backed vs anonymous residency, outstanding async transfers/allocs, reclamation/recovery latency (`DEFAULT_RECLAIM_TIMEOUT_MS=5000`), and next-workload predicted peak — distinguishing **immediate** vs **post-reclamation expected** capacity.
  - **8 boundary events:** `PreModelLoad`, `PostModelLoad`, `PreModelUnload`, `PostModelUnload`, `PreLargeAlloc`, `PreAsyncTransfer`, `PostReclaim`, `PreWorkloadAdmit`.
  - **6 OS-safe actions only:** Never drops OS caches, disables swap, edits `sysctl`/power/turbo, or kills unrelated processes.
  - **8 observed-vs-enforced safety distinctions:** configured floors, predicted violations, observed violations, actively enforced admission limits, watchdog interventions, aborted workloads, recovery outcomes, and unobserved sampling intervals.
  - > **Observed-vs-enforced caveat (`D-11`, verbatim):** *"A sampled measurement is not proof that a resource floor was continuously maintained."*
  - **Status:** `VERIFIED_SYNTHETIC` (`216/0` Rust workspace tests + C++ `actions=6/6, events=8/8, max_eval_ns=244`); integrated Stage 4 `D-11`: Exp A/B `3/3 PASS` (`sw_pk=0.0`), Exp C `1/3` (`FAIL` thermal `96°C`, `sw_d=0.0`), Exp D `#1/#2/#3/#4/#6 PASS`, `#5/#7 NOT_TESTED`, `#8 HARDWARE_BLOCKED`.

---

## 3. Adaptive Planner, Hardware Probing & Kernel Dispatch

- **`zwaan.hw_probe.v1` (`Z10B-03`, `zwaan_adaptive_exec.h` + `hw_discovery/probe_bridge.rs`):** Unified `4 MiB` pinned/pageable H2D+D2H + `4 KiB` latency PCIe probe + multi-threaded LLC-exceeding DDR sweep (`UMA` skip, `D3cold` no-wake, `rel_iqr > 0.35` fallback to `estimate_pcie_bw_gbs()`). Measured live on Stage 4 `i5-11300H` + RTX 3050 Ti: `pinned_h2d=3.1257 GB/s`, `pinned_d2h=3.2507 GB/s`, `pageable=3.0042/2.6934 GB/s`, `lat_4k=7.630/7.010 us`, `ddr_peak=42.0987 GB/s @ 8T` (`VERIFIED_SYNTHETIC` suite with live HW probe).
- **Thread pool (`Z10B-04`, `zwaan_cpu_threadpool.h`):** `AlignedGatedBarrier` (`alignas(64)`, `seq_cst` fences on wake+park, locked notify when `parked_waiters > 0`), P-core `workers[0]` affinity persistence, flat non-SMT `poll` fix (`poll=10u` instead of `0u`). Verified **`79/0`** (`VERIFIED_SYNTHETIC`) on integrated `61c1824`.
- **Dispatch & Bounded Autotuner (`D-05`, `Z10B-25/26`):** `canonicalize_graph_shape_bucket`, CUDA Graph error-910 `CudaGraphCircuitBreaker`, `GRAPH_OPT` (`n_SM >= 64` gate), opt-in `warmup_prefill`, and `zwaan.autotune.profile.v1` (`T0/T1/T2` budgets, SHA-256 HW/driver/runtime/power fingerprint, `<75°C` start / `>=92°C` taint gate, Class 0/1/2 parity guardrails, deterministic fallback, explicit user overrides). Status: `VERIFIED_SYNTHETIC` (`69/0` live GPU suite).
- **Meta-Adaptive Expert Cache (`D-02`, `Z10B-01/01b/14`):**
  - Legacy naive reactive dynamic LRU remains **`NO-GO`** (`77,461` promos / `247.1 GiB` H2D / `-73,955.7 ms` modeled loss on `gemma26`).
  - `lfu_fair_layer_rr=true` (rotating fair-RR promotion window, `O(k)` lazy decay, `O(16)` sampled victim scan, rank/count-normalized warm-start).
  - `MetaAdaptiveExpertController` (`9` policies `0..8`, `7` control params + `M*`, bounded clamps, hysteresis, min dwell, critical static fallback, explicit overrides, `0` per-token heap allocs) ships **`meta_controller_enabled=false` (default OFF)** until live A/B wins. Offline `ARGETRC v1` trace replay (`VERIFIED_SYNTHETIC` / replay): `gemma26` `static +7115.9 ms` / `fair_rr_warm +8337.0 ms` / `adaptive_meta +8381.6 ms` / `bounded_lru_cand +3752.7 ms`; `olmoe` `static +4645.8 ms` / `fair_rr_warm +4465.4 ms` / `adaptive_meta +4469.6 ms` / `bounded_lru_cand +1670.0 ms`.
- **Consumer-aware PLE (`Z10B-22`) & `shadow_scratch` (`Z10B-32`):** `ZWAAN_PLE_CONT` defaults OFF (`0`/unset; `auto` opts into consumer-aware gating); `shadow_scratch_slots` defaults `0`. Both remain gated off pending thermal-safe live A/B (`gemma4_e4b` `ZWAAN_PLE_CONT=auto` `THERMAL_ABORTED` at `CPU=95°C` under Stage 4).
- **P4 `O(B·bs)` chained prefix attach (`Z10B-02`):** Preserves `compat_digest`, `isolation_domain`, and `(prev_block_id, prev_block_gen)` ABA guard. Verified `VERIFIED_SYNTHETIC`: `test_zwaan_z72_paged_kv` `530/0` Release (`attach_1024=0.009 ms`), `528/0` ASan/UBSan.

---

## 4. Single-GPU, Multi-GPU & Distributed Execution Boundaries

> **Strict Honesty Rule (`D-08`):** Never advertise synthetic multi-GPU or simulated distributed results as physical multi-GPU benchmarks.

| Mode | Current Scope (`61c1824`) | Status |
| --- | --- | --- |
| **Single-GPU Native (`CUDA`)** | `libzwaan_native_engine` over `libggml-cuda` (`SM86` RTX 3050 Ti 4 GB verified, `cuda_sm86=7`, cooling-suspended; `SM75` T4 `COLAB_INDEPENDENT_HW` `3.70 CU`, `33/34 OK`, `1/34 CPU_ONLY_OK` `plamo2`, `cuda_sm75=33`) | `VERIFIED_REAL_MODEL` (`SM86` subset + independent `SM75`) |
| **Hybrid CPU+GPU / MoE Split-Tier** | `n_cpu_moe >= 0` + `ZWAAN_PREFILL_MODE_LAYER_MAJOR_P3` wired over C ABI (`206e52d`); `n_tensor_overrides` & `adaptive_mtp` fail closed | `VERIFIED_REAL_MODEL` (`olmoe` P3); `Qwen4 pp>2048` `HARDWARE_BLOCKED` (`>=48 GB` RAM) |
| **Multi-GPU (`zwaan_mgpu_*`)** | Topology, staging transfer, transactional allocator (`engine/src/zwaan_mgpu_*.cpp`, `142/0` unit tests) | **`VERIFIED_SYNTHETIC` only** — physical multi-GPU **`HARDWARE_BLOCKED` / `NOT_TESTED`** |
| **Distributed (`zwaan_core::distributed`)** | Protocol, mock transport, worker, coordinator, placement planner, simulator (`15/15` synthetic topologies) | **`VERIFIED_SYNTHETIC` only** — physical multi-node **`NOT_TESTED`** |

Use `tools/validation/z9_external_hw_kit.py` to collect read-only multi-GPU / external host reports (see [`../architecture/z9-external-hw-test-kit.md`](../architecture/z9-external-hw-test-kit.md) and [`../architecture/z9-execution-and-distributed.md`](../architecture/z9-execution-and-distributed.md)).
