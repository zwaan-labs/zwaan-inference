# Z9 Multi-GPU & Distributed Execution — Final Technical Handoff

- **Repository:** `zwaan-labs/zwaan-inference`
- **Base Anchor:** `origin/main @ 6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b`
- **PR-Ready Branch:** `sprint/z9-integrated` (`scratch/wt-zwaan-z9-integrated`)
- **Code HEAD Verified by Independent Verifier:** `a0686222bfa47651e54c433c785ac0ac7cdaf79b` (Commits 1–6; this handoff doc is Commit 7)
- **Physical Host:** `i5-11300H` (4C/8T, AVX-512), `32 GB RAM`, single `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4096 MiB` nominal / `~3792 MiB` CUDA-visible, SM 8.6, driver `620.85.02`, local CUDA `13.5.79`)
- **Related Issues:** `#30`, `#31` (deferred), `#44`, `#45`, `#96` (cross-ref)
- **Verdict:** **`CONDITIONAL GO`** (PR-ready local branch; no `main` merge, no push, no release, no issue closure)

---

## 1. Topology Architecture (Z9.0 Audit & Z9.1 Model)

- **Audit ([`z9-architecture-audit.md`](../architecture/z9-architecture-audit.md), `117L`):** Covers all 12 required areas on `6c909ff` (device enumeration, identity, multi-backend support, per-device memory accounting, CPU+GPU hetero execution, existing multi-GPU assumptions, tensor/layer placement, allocator ownership, KV ownership, transfer scheduling, expert residency, failure/rollback). Preserves zero-overhead single-GPU fast path.
- **Rust Topology Model ([`topology.rs`](../../rust/crates/zwaan-core/src/distributed/topology.rs), `668L`):** Models `DiscreteGpu`, `IntegratedGpu`, `UmaSoc`, `Cpu`, `PcieLinkInfo`, `PeerLink` (`NvLink`, `Xgmi`, `PcieDirectP2p`, `PcieSwitch`, `PcieRootComplex`, `UmaZeroCopy`, `HostStagedFallback`, `Unavailable`), `DeviceMemoryDomain` (per-device reserves & safety floors), `HostMemoryDomain`, and `HardwareTopology::from_hardware_profile()`.
  - Strictly separates theoretical vs measured bandwidth (`BandwidthMetric` + `BandwidthSource::{Measured, TheoreticalDerated, Unknown}`).
  - Never pools discrete GPU VRAM into one monolithic budget.
  - Never infers `p2p_verified` or `nvlink_verified` from device name strings.
  - Validates UMA non-double-counting, duplicate IDs, invalid reserves, and link integrity (`validate()`).
- **C++ Topology & Peer Matrix ([`zwaan_mgpu_topology.{h,cpp}`](../../engine/src/zwaan_mgpu_topology.cpp), `94L/149L`):** Reuses `zwaan_dedup_physical_gpus()` from `zwaan_backend.h` so multi-backend views (CUDA+Vulkan) of one physical PCI card collapse into one device. Directional `MgpuPeerMatrix` uses explicit `MgpuPeerProbeFn` seam (never name heuristics).

## 2. Placement Algorithm & Cost Model (Z9.2)

- **Cost Model ([`cost_model.rs`](../../rust/crates/zwaan-core/src/distributed/cost_model.rs), `594L`):** Always tags `basis: "analytical_estimate_not_measured"`. Accounts for prefill compute-bound vs decode memory-BW-bound regimes, inter-device activation/allreduce/expert-dispatch transfer (actual `PeerLink` measured or derated BW + latency, `2×` host-staged penalty when `!p2p_verified`), pipeline bubble `(stages - 1) / (microbatches + stages - 1)`, TP allreduce sync overhead, per-device residency, KV growth for `batch_size * concurrency`, and CPU fallback BW.
- **Planner ([`placement.rs`](../../rust/crates/zwaan-core/src/distributed/placement.rs), `976L`):** Evaluates `CpuOnly`, `SingleGpu`, `HybridCpuGpu`, `LayerSplitPipeline`, `TensorParallel`, `ExpertParallel`, and `AsymmetricLayerSplit`.
  - **Explicit user override precedence:** Honors explicit strategy/devices/ratios/KV overrides or fails closed (`ExplicitConstraintUnsatisfied` / `InvalidOverride`); never silently mutates constraints.
  - **Single-GPU fast path:** Evaluated first; selects `SingleGpu` (`single_gpu_fast_path = true`) whenever 1 GPU fits and beats multi-GPU cost including transfer/sync overhead (`igpu_plus_dgpu` selects `single_gpu_faster_than_multi_gpu`).
  - **Asymmetric partitioning & KV co-location:** Splits contiguous pipeline stages proportionally by capacity/compute across unequal GPUs (e.g., 4+8, 8+12, 12+24, unequal BW) and co-locates KV with owning attention layer weights.
  - **iGPU + dGPU:** Never pools UMA RAM with dGPU VRAM; skips iGPU unless net beneficial within UMA safety floor.
  - **MoE Expert Parallelism & Auto-TP:** Auto-TP gated on homogeneous verified P2P/NVLink/XGMI; EP evaluated for MoE when dispatch/combine beats CPU streaming.

## 3. Implemented Modules (All `< 1000` Lines, Zero New Mandatory Deps)

| Layer | File | Lines | Scope |
|---|---|---:|---|
| Docs | `docs/architecture/z9-architecture-audit.md` | 117 | Z9.0 12-area single-GPU audit |
| Docs | `docs/architecture/z9-topology-and-placement.md` | 143 | Z9.1/Z9.2 specs |
| Docs | `docs/architecture/z9-execution-and-distributed.md` | 126 | Z9.3/Z9.4 specs & limitations |
| Docs | `docs/architecture/z9-abi-and-dependency-rfcs.md` | 134 | RFC-Z9-DEP-01, RFC-Z9-ABI-01..04, `#44`/Z7.7/Z8 |
| Docs | `docs/architecture/z9-external-hw-test-kit.md` | 59 | External HW/Colab kit guide |
| Rust | `rust/crates/zwaan-core/src/distributed/mod.rs` | 33 | Re-exports all 8 Z9 modules |
| Rust | `rust/crates/zwaan-core/src/distributed/topology.rs` | 668 | Z9.1 device/link/memory topology |
| Rust | `rust/crates/zwaan-core/src/distributed/cost_model.rs` | 594 | Z9.2 analytical cost model |
| Rust | `rust/crates/zwaan-core/src/distributed/placement.rs` | 976 | Z9.2 multi-device placement planner |
| Rust | `rust/crates/zwaan-core/src/distributed/simulator.rs` | 810 | Z9.5 deterministic 15-scenario simulator |
| Rust | `rust/crates/zwaan-core/src/distributed/protocol.rs` | 399 | Z9.4 scope, 8-field `ModelIdentity`, negotiation |
| Rust | `rust/crates/zwaan-core/src/distributed/transport.rs` | 593 | Z9.4 `DistributedTransport` + `InProcessMockTransport` |
| Rust | `rust/crates/zwaan-core/src/distributed/worker.rs` | 627 | Z9.4 lifecycle, `KvMemoryOwnershipTable`, mock worker |
| Rust | `rust/crates/zwaan-core/src/distributed/coordinator.rs` | 848 | Z9.4 routing, backpressure, lease-expiry recovery |
| Rust | `rust/crates/zwaan-core/tests/z9_topology_placement.rs` | 568 | Topology/placement/15-scenario tests |
| Rust | `rust/crates/zwaan-core/tests/z9_distributed_foundations.rs` | 966 | 12 distributed invariant tests |
| Rust | `rust/crates/zwaan-core/src/lib.rs` | 24 (`+1`) | `pub mod distributed;` |
| C++ | `engine/include_internal/zwaan_mgpu_topology.h` / `src/*.cpp` | 94 / 149 | Device dedup & `MgpuPeerMatrix` |
| C++ | `engine/include_internal/zwaan_mgpu_transfer.h` / `src/*.cpp` | 239 / 690 | Staging ring, P2P/pinned/pageable, sync-error fixes |
| C++ | `engine/include_internal/zwaan_mgpu_exec.h` / `src/*.cpp` | 218 / 467 | Per-device allocator, rollback, `MgpuBackendBundle` |
| C++ | `engine/tests/test_zwaan_z9_mgpu.cpp` | 853 | 142 assertions (real GGML host + seams) |
| CMake | `engine/CMakeLists.txt` | 328 (`+4`) | Registers `zwaan_mgpu_*` + `test_zwaan_z9_mgpu` |
| Python | `tools/validation/z9_external_hw_kit.py` | 958 | Pure stdlib CLI (`discover`, `plan-matrix`, `colab-manifest`, `--self-test`) |

## 4. Synthetic Validation Matrix (Z9.5 — `workload_kind: "synthetic_test"`)

- **Artifact:** `scratch/z9-results/synthetic_validation_matrix.json`
- **SHA-256:** `61416091fd95b3c3ae24b0e446aedfbd6d19b014a8dac347a0c4bc8fd2316956`
- **Schema:** `zwaan.z9.synthetic_matrix.v1` · `throughput_basis: "analytical_estimate_not_measured"` · `physical_multi_gpu_verified: false` · **`15/15 all_invariants_passed: true`**

> These figures are analytical/simulated placement checks, **not** physical multi-GPU throughput measurements.

| # | Scenario | Selected Strategy | Devices | Fast Path | Est. Total (ms, analytical) | Checks |
|---:|---|---|---|---:|---:|---|
| 1 | `cpu_only` | `cpu_only` | `[0]` | false | 9372.692 | PASS |
| 2 | `single_4gb` | `single_gpu` | `[0]` | true | 812.172 | PASS |
| 3 | `dual_4_4gb` | `layer_split_pipeline` | `[0, 1]` | false | 1902.731 | PASS |
| 4 | `asym_4_8gb` | `asymmetric_layer_split` | `[1, 0]` | false | 2542.030 | PASS |
| 5 | `asym_8_12gb` | `asymmetric_layer_split` | `[1, 0]` | false | 2661.447 | PASS |
| 6 | `asym_12_24gb` | `asymmetric_layer_split` | `[1, 0]` | false | 2979.985 | PASS |
| 7 | `dual_24_24gb` | `tensor_parallel` | `[0, 1]` | false | 3407.773 | PASS |
| 8 | `dual_48_48gb` | `tensor_parallel` | `[0, 1]` | false | 3445.901 | PASS |
| 9 | `quad_80_80gb` | `tensor_parallel` | `[0, 1, 2, 3]` | false | 931.085 | PASS |
| 10 | `uma_128gb` | `single_gpu` | `[0]` | true | 9080.692 | PASS |
| 11 | `igpu_plus_dgpu` | `single_gpu` | `[0]` | true | 564.715 | PASS |
| 12 | `p2p_unavailable` | `hybrid_cpu_gpu` | `[0, 2]` | false | 9556.698 | PASS |
| 13 | `unequal_bandwidth` | `asymmetric_layer_split` | `[0, 1]` | false | 5581.962 | PASS |
| 14 | `device_memory_pressure` | `cpu_only` | `[1]` | false | 8330.909 | PASS |
| 15 | `device_failure_and_rollback` | `tensor_parallel` | `[0, 1]` | false | 1442.534 | PASS (`leaked=0`) |

## 5. Physical Single-GPU Regression Evidence (HW-LOCK, RTX 3050 Ti SM 8.6)

- **Baseline evidence:** `scratch/z9-results/baseline_single_gpu.json` (`6c909ff`)
- **Integrated evidence:** `scratch/z9-results/z9_single_gpu_regression.json` (`a068622`)
- **Workload:** `z5_native_bench`, `qwen2.5-0.5b` `q4_0`, `ngl=99`, `ctx=512`, `pp=64`, `gen=32`, 3 trials, identical `gen_tokens` vs `6c909ff`

| Metric | Baseline (`6c909ff`) | Z9 Integrated (`a068622`) | Delta |
|---|---:|---:|---:|
| Median prefill (tok/s) | 6860.30 | 6866.72 | +0.09% |
| Median TTFT (ms) | 9.329 | 9.320 | -0.09% |
| Median decode (tok/s) | 336.673 | 334.693 | -0.59% |
| Median ITL p50 / p95 (ms) | 2.953 / 3.008 | 2.964 / 3.019 | +0.37% / +0.35% |
| Peak VRAM delta (MiB) | 374 | 374 | 0 MiB |
| VRAM before / after (MiB used) | 10 / 10 | 10 / 10 | **0 MiB leak** |

### Contract & Suite Gates (Phase C Independent Verifier)
- **Public C ABI:** `47/47` exact match (`LC_ALL=C`) on `libzwaan_native_engine.so`; strict `cc -std=c99 -Wall -Wextra -Werror` PASS.
- **Linkage:** `ZERO_LIBLLAMA`, `ZERO_LIBGOMP` on `libzwaan_native_{core,runtime,engine}.so`.
- **Substrate & Policy:** Zero edits to frozen paths, `include/zwaan_engine.h`, `Cargo.{toml,lock}`, `engine/cmake/ggml_substrate/`, `engine/patches/`, or `Co-Authored-By`.
- **C++ (CUDA SM 8.6 + CPU):** `test_zwaan_z9_mgpu` `142/142` PASS (`332 ms`); `test_zwaan_c99_abi` PASS (`backend=cuda devices=2`, `277 ms`); `test_zwaan_z72_abi_info` `10/10` PASS; `test_zwaan_z72_paged_kv` `467/467` PASS (`swa max_abs_diff=0.0`, `digest_no_rss=0 KiB`).
- **Rust workspace:** `cargo fmt --check` OK; `cargo clippy --workspace --all-targets -- -D warnings` OK; `184 passed / 0 failed / 6 ignored` (`zwaand/tests/daemon_integration.rs` 3/3 passed with `NO_PROXY=127.0.0.1,localhost` after sandbox proxy returned HTTP 400).
- **Python:** `py_compile` OK; `z9_external_hw_kit.py --self-test` `SELF_TEST_OK checks=7`; `pytest tests/test_import_hygiene.py tests/test_pr_policy.py` `41/41` PASS.

## 6. External Hardware & Colab Test Kit

- Script: [`tools/validation/z9_external_hw_kit.py`](../../tools/validation/z9_external_hw_kit.py) (`958L`, pure Python 3 stdlib, zero network calls, zero PII).
- Guide: [`docs/architecture/z9-external-hw-test-kit.md`](../architecture/z9-external-hw-test-kit.md) (`59L`).
- Subcommands: `discover` (D3cold-safe PCIe/NUMA/GPU discovery, theoretical vs measured separation, scrubbed bus hash), `plan-matrix` (`nootxlm` `serving_extension`-compatible JSON with explicit `NOT_TESTED` for absent hardware), `colab-manifest` (pinned release ref validated against strict regex and embedded via `printf` + `shlex.quote`, aligned with `release-strategy-v3.md §5`), `--self-test`.

## 7. Distributed Execution Limitations & Honest `NOT_TESTED` Disclosures

- **No real multi-node network transport shipped:** Z9.4 provides `DistributedTransport` trait + deterministic `InProcessMockTransport` only (zero TCP/UDP/gRPC/RDMA sockets or listeners).
- **No collective backend enabled by default:** Zero NCCL/RCCL/MPI linkage; zero `ggml_backend_comm_*` symbols exist in `6c909ff`.
- **No physical multi-GPU verification:** Host has 1× RTX 3050 Ti (`4 GB`). Physical `2×`/`4×` GPU execution, P2P/NVLink/xGMI transfers, multi-GPU bandwidth measurement, and `>= 8–80 GB` `c=8/16/32` serving are **`NOT_TESTED`**.
- **Single-GPU runtime not rewritten:** Existing `Qwen2Runner` / `Scheduler` remain intact; Z9 modules are standalone, tested foundations ready for opt-in integration after user ABI/dependency approvals and external multi-GPU runs.
- **Unverified optional backends:** Apple Silicon Metal, AMD ROCm/MI300X, Vulkan multi-GPU, and local CUDA `12.8` remain **`NOT_TESTED`**.

## 8. Dependency & ABI RFCs (Awaiting Explicit User Approval)

Detailed in [`docs/architecture/z9-abi-and-dependency-rfcs.md`](../architecture/z9-abi-and-dependency-rfcs.md):
- **`RFC-Z9-DEP-01`:** Feature-gated optional NCCL/RCCL/MPI/GGML-RPC plugins (`OFF` by default; dynamic `ggml_backend_reg_get_proc_address` discovery; fail-closed if explicitly requested and absent).
- **`RFC-Z9-ABI-01` (`ABI-GATE-01`, `#30`):** Async request-level host/device DMA migration across C ABI (`zwaan_native_abi_exec.cpp:488` hardcodes `async_transfer=false`).
- **`RFC-Z9-ABI-02` (`ABI-GATE-02`, `#30`/`#45`):** C ABI `isolation_domain` / `seal_seq_prefix` / `attach_cached_prefix` (private-by-default `None`).
- **`RFC-Z9-ABI-03` (`ABI-GATE-03`, `#31`):** Deferred persistent KV & hybrid-state serialization (blocked on `#26`/`#27` + Z8 hybrid/format stability).
- **`RFC-Z9-ABI-04`:** Proposed additive C ABI v2 multi-device topology, placement, and per-device telemetry surface (`47/47` v1 ABI untouched).

## 9. PR-Ready Local Commits (`sprint/z9-integrated` off `6c909ff`)

| Order | SHA | Commit |
|---:|---|---|
| 1 | `18db465` | `docs(z9): add single-GPU audit, topology/placement, execution specs, and RFCs` |
| 2 | `c1fdf2f` | `feat(z9): add multi-gpu topology, cost model, placement planner, and synthetic simulator` |
| 3 | `3d65406` | `feat(z9): add distributed foundations (protocol, mock transport, worker, coordinator)` |
| 4 | `e264b87` | `feat(z9): add GGML multi-GPU topology, transfer staging, and transactional allocator` |
| 5 | `2b58537` | `build(z9): wire zwaan-core distributed module and zwaan_mgpu runtime` |
| 6 | `a068622` | `feat(z9): add stdlib external hardware discovery and validation kit` |
| 7 | *(this commit)* | `docs(z9): add final technical handoff for sprint/z9-integrated` |

Cross-swarm handoffs & replies written in `scratch/global-coordination/`:
- `requests/z9-to-z8-cmake-001-reply.json` (answers Z8's `engine/CMakeLists.txt` claim notice; confirms minimal 4-line additive edit, zero touch to `tests/cpp/CMakeLists.txt`).
- `handoffs/z9-to-z77-integration-handoff.json` (integration summary, `ABI-GATE-01..03`, audit finding on mixed-KV dispatch mismatch).
- `handoffs/z9-to-z8-moe-contract-handoff.json` (G4 MoE ABI wiring `#28/#96` & `#31` dependency).

## 10. Verdict — **`CONDITIONAL GO`**

All Z9 deliverables, contract invariants (`47/47` ABI, `ZERO_LIBLLAMA`/`ZERO_LIBGOMP`, zero new GGML patches — pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch` remains `INTERIM_RETAINED` in CI/release CPU builds and `scripts/build_backend.sh:162` under `D-04`/`Z10B-40`, `< 1000L`), synthetic topology checks (`15/15`), independent verifier reviews (3 real defects caught & fixed in Wave 1), and physical RTX 3050 Ti single-GPU regression checks (`0 MiB` leak, identical `gen_tokens`, prefill `+0.09%`, decode `-0.59%`) passed.

**Conditions before lifting `CONDITIONAL GO` to full `GO`:**
1. Run `tools/validation/z9_external_hw_kit.py` on physical multi-GPU hardware (2+ GPUs / NVLink / PCIe P2P & non-P2P / `8–80 GB` hosts) to lift `NOT_TESTED` disclosures.
2. Explicit maintainer approval before any ABI change (`RFC-Z9-ABI-01..04`), optional collective dependency (`RFC-Z9-DEP-01`), `main` merge (`--rebase` via normal CI), or release.
3. Coordinate Z8 G4 MoE ABI wiring (`#28`/`#96`) and Z7.7 fixes (`lock.rs`, `READY_UNEXPECTED`, non-FA masked-hole drift) before enabling multi-GPU MoE serving or persistent KV (`#31`).
