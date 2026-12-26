# Z10-A Research Decision Ledger (`D-01`..`D-11`)

> **Date:** `2026-12-26`  
> **Decision Authority:** Maintainer Approval (`APPROVED — Z10-A Research Acceptance & Z10-B Scope Revision`, `Z10-B — Format Compatibility & Execution Independence`, and `Z10-B ADDENDUM — Sequence-Aware Adaptive Resource Management` [nootxlm technical feedback])  
> **Accepted Research Baseline:** `sprint/z10a-architecture-intelligence` @ `74ca99421a99d6f9eb8d0b59533f836ec8646828` (base `origin/main` @ `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b`; verifier sign-off `P0=0, P1=0`; `D-01`..`D-10` recorded at `532a60ff`)  
> **Prototype Evidence Branch (unmerged):** `sprint/z10a-prototypes` @ `8edfcea289c876d345b3ce63d06c20f27809e4c4`  
> **Execution Boundary:** **Z10-A is CLOSED/ACCEPTED. Z10-B is NOT started** (gated on Z7.7, Z8, and Z9 integration + explicit user start approval).

---

## Decision Summary Matrix

| ID | Topic | Status | Target Phase | Supersedes / Clarifies |
|---|---|---|---|---|
| **`D-01`** | Approved optimization integration candidates (7 tracks) | `APPROVED` | `Z10-B.2`–`Z10-B.3` | `CONDITIONAL GO` items gated on matched A/B + regression |
| **`D-02`** | **Meta-Adaptive Expert Cache Policy Controller** (NEW) | `APPROVED` | `Z10-B.2` | Keeps legacy naive dynamic LRU `NO-GO`; adds dynamic policy selection |
| **`D-03`** | Architecture, correctness & algorithm consolidation | `APPROVED` | `Z10-B.0`–`Z10-B.1` | Mandatory post-Z7.7/Z8/Z9 re-audit; safe removal only |
| **`D-04`** | **GGML Patch Independence** (Policy Revision) | `APPROVED` | `Z10-B.3` | **Rejects** prior `Z10B-40` Option A/B permanent exception |
| **`D-05`** | Adaptive kernel architecture & bounded autotuning | `APPROVED` | `Z10-B.3` | Modular backend contracts; no RTX 3050 Ti overfitting |
| **`D-06`** | Performance stretch targets (`40+` decode, `500+` prefill) | `APPROVED` | `Z10-B.4` | **Supersedes** "abandon `500 tok/s`" framing; strategy-scoped |
| **`D-07`** | Open-source IP, provenance & commercial strategy | `APPROVED` | `Z10-B.5` | No unilateral license/ownership/enforcement/launch changes |
| **`D-08`** | Expanded Z10-B roadmap (`Z10-B.0`..`Z10-B.8`) | `APPROVED` | `Z10-B.0`–`Z10-B.8` | Adds full docs/visibility (`B.7`, 28 items) & release prep (`B.8`, 16 gates) |
| **`D-09`** | Execution boundary & integration gates | `LOCKED` | Pre-`Z10-B.0` | Z10-B NOT started; awaits Z7.7/Z8/Z9 merge + explicit GO |
| **`D-10`** | **Format Compatibility & Execution Independence** (NEW) | `APPROVED` | `Z10-B.3` | 4-layer decoupling; GGML as substrate, not architecture authority |
| **`D-11`** | **Sequence-Aware Adaptive Resource Management** (`nootxlm` Addendum) | `APPROVED` | `Z10-B.0/B.3/B.4/B.6/B.7/B.8` | Formal sequence-level resource safety release gate; extends `#38` |

---

## `D-01` — Approved Optimization Integration Candidates

The following 7 optimization tracks from Z10-A (`09-experimental-prototype-results.md`, `11-ranked-optimization-backlog.md`) are approved as **production integration candidates** for Z10-B:

1. **Linear-time prefix attachment hashing** (`P4`, `Z10B-02` — `687×–782×` at `N=32768`, `GO` prototype).
2. **Fair round-robin expert promotion** (`P2`, `Z10B-01` — `+9.64 pp` cold / `+1.09 pp` warm / `-15.1%` H2D on real `gemma26` trace, `GO` prototype).
3. **Multi-threaded, LLC-exceeding DDR bandwidth measurement** (`P3`, `Z10B-03` — fixes `2.37×` underestimate of legacy `32 MiB 1T` probe, `GO` prototype).
4. **Real PCIe bandwidth and latency probing** (`P3`, `Z10B-03` — pinned/pageable H2D+D2H + `4 KiB` latency bridged to Rust, `GO` prototype).
5. **Expert transfer optimization** (`Z10B-21` / `Z10B-32` / `Z10B-33` — persistent prefill scratch, sparse scatter, non-evicting prefetch, and transfer-cost-aware admission where validated).
6. **Thread pool alignment, synchronization and affinity improvements** (`P1`, `Z10B-04` / `Z10B-43` — `alignas(64)` + gated notify, `workers[0]` P-core affinity persistence, flat/non-SMT `poll` fix, `CONDITIONAL GO`).
7. **Consumer-aware adaptive PLE optimization** (`PLE` `f2b3614` / `de24c4c` concept, `Z10B-22` — opt-in / consumer-detected gating; default-ON stays `NO-GO` until cross-model & `ZWAAN_PLE_STORAGE=1` verification passes, `CONDITIONAL GO`).

**Binding gate:** Every `CONDITIONAL GO` candidate MUST pass matched A/B, numerical correctness, and regression validation before production integration (no blind promotion to default ON).

---

## `D-02` — Meta-Adaptive Expert Cache Policy Controller (NEW)

- **Existing naive dynamic LRU status:** The existing failed reactive dynamic LRU implementation remains **`NO-GO`** (`09 §3`, `77,461` promos / `247.1 GiB` H2D / `-73,955.7 ms` modeled net loss).
- **New Z10-B design track (`Z10-B.2`):** Design, implement behind controlled gating, and empirically validate a **Meta-Adaptive Expert Cache Policy Controller** that dynamically selects and tunes **both cache contents and the cache management policy** based on hardware and workload characteristics.
- **Candidate policy space (all 9 required):**
  1. Static residency
  2. LFU
  3. LRU *(bounded candidate only — never replacing the `NO-GO` verdict on the legacy naive implementation)*
  4. Recency-frequency hybrid
  5. Cost-aware admission and eviction
  6. Layer-aware fair promotion
  7. Phase-specific prefill/decode policies
  8. Domain-profile initialization
  9. Adaptive residency
- **Control parameters (all 7 required):**
  1. Recency/frequency weights
  2. Promotion budget
  3. Layer-level capacity distribution
  4. Minimum profitable reuse threshold
  5. Admission/eviction aggressiveness
  6. Cache capacity
  7. Transfer versus compute break-even
- **Mandatory architectural & control invariants:**
  - **Reuse existing closed-loop control architecture** (`rust/crates/zwaan-core/src/adaptive_control/`, `zwaan_residency.cpp`, `safety_floor.rs`) — **zero conflicting parallel control loops**.
  - Bounded adaptation ranges with explicit hard safety clamps.
  - Hysteresis and minimum dwell time before policy switches (prevent policy thrashing).
  - Deterministic safe fallback (e.g. conservative static/LFU + `fair_rr`).
  - Explicit user override flags (policy pin, disable adaptation, manual budgets).
  - Low hot-path overhead (zero per-token heap allocs or heavyweight locks inside decode).
- **Mandatory validation protocol:**
  - Compare against **static**, **LFU**, **LRU**, **fair RR**, and **existing adaptive** baselines.
  - Validate on **real routing traces**, **held-out (disjoint SHA-256) workloads**, and **physical end-to-end inference runs**.
  - **Complexity guard:** Do **not** assume a more complex adaptive policy is automatically superior; simpler policies win if they match or beat adaptive switching inside measurement noise.

---

## `D-03` — Architecture, Correctness & Consolidation

- All verified architecture, correctness, and technical debt findings in `01`, `01a`, `01b`, `02`, `03`, and `09` are accepted as Z10-B candidates (excluding items already resolved by `z77/stabilization @ 1f04b59`).
- Mandatory **post-Z7.7, Z8, and Z9 integration re-audit** (`Z10-B.0`) before opening Phase 1+ PRs.
- Avoid duplicate implementations across Rust/C++/Python.
- Remove redundant algorithms and abstractions **only after** verifying reachability, platform-specific usage (`#ifdef`/`#[cfg]`), public API/ABI compatibility (`47` symbols), and regression safety.

---

## `D-04` — GGML Patch Independence (POLICY REVISION)

> **Policy Revision:** The prior `Z10B-40` Option A/B strategy (documenting `pr33386` as a permanent CPU-only downstream patch exception) is **REJECTED as the final solution**.

- **Target:** Remove `engine/patches/ggml-cpu-q40-repack-pr33386.patch` and **any associated hidden patch dependency** from Zwaan builds and CI/release workflows.
- **No-regression rule:** Do **not** merely delete the patch and accept a performance regression. Develop and validate a superior Zwaan-owned execution and optimization strategy using **unmodified GGML substrate**.
- **Mandatory 11-axis evaluation:**
  1. Native weight layout and repacking
  2. CPU cache locality
  3. Quantized compute paths
  4. Hardware-adaptive kernel dispatch
  5. Persistent thread pool behavior
  6. Buffer ownership and lifetime
  7. File-backed versus anonymous memory
  8. Memory amplification
  9. Cold/warm execution
  10. CPU/GPU overlap
  11. Quantization-specific execution
- **Hard constraints:** Preserve GGML as the computation substrate; do **not** reintroduce `libllama` or mandatory `libgomp`; do **not** create an unnecessary permanent GGML fork.
- **Interim state & honesty rule:** Until the replacement passes matched numerical correctness, resource safety, and performance validation, retain the existing working path **and document its actual patch dependency accurately**. If a superior non-regressing replacement cannot be established, **report the blocker explicitly rather than hiding the regression**.

---

## `D-05` — Adaptive Kernel Architecture

- Approved for Z10-B (`Z10-B.3`, referencing RFCs `07` and `08`):
  - Hardware- and workload-adaptive kernel dispatch via **modular backend contracts**.
  - Bounded autotuning (`T0`/`T1`/`T2` budgets), persistent hardware/driver/runtime/power-fingerprinted profiles, deterministic invalidation, safe deterministic fallbacks, thermal taint guards, numerical parity guardrails, and explicit user overrides.
  - **Anti-overfitting:** Do **not** overfit dispatch heuristics or thresholds to the reference `i5-11300H` + `RTX 3050 Ti` laptop.

---

## `D-06` — Performance Targets Policy Revision

- Preserve **`40+` sustained decode tok/s** as a **stretch target**.
- Preserve **`500+` prefill tok/s** as an **exploratory stretch target** (superseding prior `06`/`11`/`12` wording that treated `500 tok/s` as ready to abandon).
- **Roofline re-evaluation mandate (`Z10-B.4`):** The `7.99 ms/tok` PCIe Gen3 x4 bound (`06 §4.3`) applies specifically to the **current unamortized full-expert PCIe Gen3 x4 streaming strategy** — do **not** treat a limitation of the current execution strategy as a universal physical impossibility. Re-evaluate alternative execution strategies including layer-major processing, batching, expert reuse, and transfer amortization.
- **Honesty guard:** Zero fabricated performance claims, zero quality compromises, and zero unsafe resource behavior (swap storms, OOM, thermal violations).

---

## `D-07` — Open-Source IP, Provenance & Commercial Strategy

All 9 items are approved for Z10-B (`Z10-B.5`):
1. Apache-2.0 core preservation (core engine remains free and unrestricted).
2. `LICENSE`/`NOTICE` and third-party attribution audit.
3. SPDX/REUSE metadata standardization.
4. SBOM generation (CycloneDX/SPDX).
5. Signed future release tags.
6. Artifact provenance attestations (Sigstore / GitHub Actions).
7. Complete source distribution and patch provenance (incl. `MANIFEST.in` coverage of any interim patch/build script).
8. License compatibility verification (incl. PR-time `cargo-deny`).
9. **Free Engine, Paid Expertise** commercial strategy alignment.

**Hard boundary:** Zero unilateral license changes, ownership changes, legal enforcement actions, or commercial launches.

---

## `D-08` — Expanded Z10-B Scope (`Z10-B.0`..`Z10-B.8`)

Canonical roadmap (`docs/plans/z10a-z10b-implementation-roadmap.md`) is expanded to 9 phases:
- `Z10-B.0` — Integrated architecture re-audit
- `Z10-B.1` — Correctness, technical debt and algorithm consolidation
- `Z10-B.2` — Algorithmic optimization and meta-adaptive expert cache
- `Z10-B.3` — Adaptive kernels, format execution independence and GGML patch independence
- `Z10-B.4` — Global adaptive control and heterogeneous execution consolidation
- `Z10-B.5` — Security, IP protection, license integrity and artifact provenance
- `Z10-B.6` — Full validation and matched competitive benchmarks
- `Z10-B.7` — Complete documentation and project visibility overhaul (**28 mandatory deliverables**; distinguish verified vs experimental vs planned; never advertise synthetic multi-GPU results as physical; public announcements & external publication require explicit user approval)
- `Z10-B.8` — Release candidate, final release readiness and stable release preparation (**16 mandatory release criteria**; no release with unresolved correctness or resource-safety blockers; unavailable physical hardware marked `NOT_TESTED`; no automatic version bump, tag creation, release publication, or external announcement without explicit user approval)

---

## `D-09` — Execution Boundary

- Z10-A research outputs and independent verifier report (`P0=0, P1=0`) are **accepted**.
- Z10-B implementation remains **gated on Z7.7, Z8, and Z9 integration** AND **explicit maintainer start approval**.
- Do **not** start Z10-B prematurely, merge into `main`, push remotes, bump versions, cut tags/releases, or publish external announcements.

---

## `D-10` — Format Compatibility & Execution Independence (NEW)

- **Core mandate:** Preserve and expand compatibility with existing model formats and quantization ecosystems **without inheriting their originating inference engines' execution policies or mandatory downstream patches**.
- **Strict 4-layer decoupling:**
  1. **Model serialization** (on-disk container/shard parsing: GGUF, SafeTensors, and other approved formats)
  2. **Quantization representation** (canonical numeric semantics, block schemas, dequant/scale contracts)
  3. **Internal tensor layout** (hardware-adaptive repacked/tiled/aligned runtime representations; read-only w.r.t. original model files)
  4. **Execution strategy** (scheduling, kernel dispatch, memory placement, transfer amortization, graph/overlap policy)
- **Ecosystem & substrate principles:**
  - Preserve **GGUF** compatibility and expand support for **SafeTensors** and other approved formats (coordinated with Z8; zero duplicate loaders).
  - Support **quantization-specific execution paths** independently of the original inference engine.
  - Retain **GGML** as a **reusable computation substrate**, **not** as the authority over Zwaan's execution architecture.
  - Reuse efficient upstream kernels where appropriate; develop **Zwaan-owned kernels, weight layouts, repacking strategies, and dispatch mechanisms** where measured evidence demonstrates an advantage.
  - Permit hardware-adaptive internal representations **without modifying original model files or silently degrading numerical quality**.
  - Eliminate mandatory downstream GGML patches through validated native alternatives (`D-04`).
  - Maintain explicit capability detection, safe deterministic fallbacks, and format-specific correctness validation.
  - Avoid unnecessary reimplementation and permanent substrate forks.
- **Strategic objective:** Execute supported models **more efficiently** than originating engines (e.g. `llama.cpp`, `vLLM`) by selecting the best available computation, memory, scheduling, and data movement strategies per hardware/workload combination.
- **Mandatory acceptance gate:** All new execution paths MUST pass matched **correctness**, **performance**, **memory safety**, and **cross-platform regression** gates.

---

## `D-11` — Sequence-Aware Adaptive Resource Management (`nootxlm` Addendum)

- **Attribution:** Credit **`nootxlm`** for the sequence-condition hypothesis, controlled recovery experiment, and observed-versus-enforced safety distinction.
- **No-duplication rule:** Extend existing adaptive controller and existing `nootxlm` benchmark protocol (`#38`, `docs/benchmarks/nootxlm-matched-comparison-protocol.md`) — do **not** create duplicate controllers or parallel benchmark protocols.

### 1. Sequence-Aware Resource Safety (8 Required Factors)
Evaluate resource safety across **consecutive workloads**, not only isolated inference runs. Extend the existing adaptive resource controller to account for:
1. Residual memory pressure from previous workloads
2. RAM, VRAM, swap, and compressed-memory trends
3. Model loading and unloading history
4. Allocator fragmentation
5. File-backed versus anonymous memory residency
6. Outstanding asynchronous transfers and allocations
7. Resource reclamation and recovery latency
8. Predicted peak resource requirements of the next workload

Explicitly distinguish **immediately available capacity** from **capacity expected to become available after reclamation**.

### 2. Adaptive Recovery & Admission (6 Actions, Strict OS Safety)
Before admitting a new workload, evaluate both instantaneous resource availability and accumulated resource pressure. Permitted controller actions:
1. Proceed normally
2. Select a lower-memory execution strategy
3. Reduce optional cache allocations
4. Defer admission until sufficient resources recover
5. Perform safe reclamation of **engine-owned** resources
6. Reject the workload with actionable diagnostics

**OS safety prohibitions:** Do **not** forcibly clear operating-system caches, disable swap, modify `sysctl` settings, or terminate unrelated processes. Reuse the existing closed-loop architecture (`adaptive_control/`, `safety_floor.rs`, `zwaan_residency.cpp`, `zwaan_admission.h`); **avoid introducing competing resource controllers**.

### 3. Observed vs Enforced Safety (8 Explicit Distinctions)
1. Configured resource floors
2. Predicted floor violations
3. Observed floor violations
4. Actively enforced admission limits
5. Watchdog interventions
6. Aborted workloads
7. Recovery outcomes
8. Unobserved intervals between telemetry samples

> **Invariant statement:** *"A sampled measurement is not proof that a resource floor was continuously maintained."*

Investigate event-driven checks at critical allocation, transfer, and model-transition boundaries alongside bounded periodic telemetry; measure both **monitoring overhead** and **detection latency**.

### 4. Mandatory Sequence Validation (`nootxlm` Protocol Extension)
- **Experiment A — Accumulated Pressure:** `>= 3` consecutive cold-model starts without artificially resetting residual system pressure between runs.
- **Experiment B — Controlled Recovery:** Repeat the same sequence with swap and relevant memory-pressure indicators returning to a predefined baseline tolerance between runs. If natural recovery cannot complete within the configured timeout, **record the failure explicitly**.
- **Experiment C — Matched-Capacity Repacking:** Compare repack ON, repack OFF, current default, and the proposed Zwaan-owned replacement (`D-04`) using **identical expert-cache capacities** and matched execution configurations.
- **Experiment D — Mixed Workload Sequences:** Validate all 8 transitions: (1) repeated loading of the same model, (2) switching between different model architectures, (3) switching between different quantization formats, (4) short-to-long context transitions, (5) concurrent serving followed by model switching, (6) failed allocation followed by a valid workload, (7) cancellation and subsequent recovery, (8) multi-GPU placement changes where physical hardware is available.

Preserve raw measurements, failed runs, and aborted sequences.

### 5. Sequence-Level Metrics (13 Required — Separate Measured / Estimated / Unavailable)
1. Peak and cumulative additional swap · 2. Minimum resource headroom · 3. Observed and enforced floor violations · 4. Time spent below configured floors · 5. Resource recovery time · 6. Admission and rejection decisions · 7. Model readiness latency · 8. Per-run and sequence-level throughput · 9. Memory reclamation efficiency · 10. Residual allocations and fragmentation · 11. Telemetry overhead · 12. Watchdog interventions · 13. Successful workload completion ratio.

### 6. Falsifiable Hypothesis
Determine empirically whether sequential repacking failures arise from:
1. Intrinsic repacking memory amplification
2. Residual state accumulated between runs
3. Allocator fragmentation
4. Operating-system memory reclamation behaviour
5. Incorrect resource admission
6. Interactions between these factors

Do **not** assume the conclusion in advance. The current default matching repack OFF must **not** be presented as proof that adaptive policy selection has already been validated.

### 7. Release Integration
Integrated across **`Z10-B.0`**, **`Z10-B.3`**, **`Z10-B.4`**, **`Z10-B.6`**, **`Z10-B.7`**, and **`Z10-B.8`**. **Sequence-level resource safety is a formal release gate** (`Z10-B.8`). Production implementation remains subject to the existing Z10-B start gate (`D-09`).
