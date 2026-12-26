# Z10-A -> Z10-B Canonical Implementation Roadmap (Deliverable 12 — Expanded `Z10-B.0`..`Z10-B.8`)

> [!NOTE]
> **Z10-B Live Execution Sync (`2026-12-26`, `sprint/z10b-integrated` @ `61c1824`):** B.0 re-audit (`28b201ab`), Stage 4 Dynamic Boost canonical baseline (`f588efbb`), B.1 (`04ccf3a`/`3830179`), B.2 (`47bac5d`), B.3 (`9d4d993` + `ed63a6a`/`2e51cb1`/`2e5efb5`), B.4 (`ac48c1e`/`61c1824`), and B.5 (`e61f554f`/`ed9b956a`) are verifier-passed and integrated. B.6 final validation is in progress (`#57`); B.7 docs/visibility drafts are staged on `sprint/z10b-docs` ([`b7-deliverables-index.md`](../research/z10b/b7-deliverables-index.md)); B.8 RC matrix is in [`z10b-release-readiness.md`](z10b-release-readiness.md). **Zero auto-merge to `main`, zero unapproved ABI changes, zero auto version bumps/tags/releases, and zero external announcements without user approval.**

- **Decision ledger (binding authority):** [`../research/z10a/12-research-decision-ledger.md`](../research/z10a/12-research-decision-ledger.md) (`D-01`..`D-11`)
- **Audited baseline:** `origin/main` @ `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`0.1.0-beta.5`, C ABI v1 `47` frozen `T zwaan_*` symbols, GGML pin `1579b02545274244eb159d204218d8dfab37baf0`)
- **Integrated prerequisite baseline:** `origin/main` @ `b9894d9c72d5bb536492a3b91015d87205f4bf1c` (tree `77636a8562a45ec7f4a3189dc3187b18890a5a8d`; PRs `#110`–`#114` merged — Z7.7 `#110`/`#111`, Z9 `#112`, Z8 `#113`, Z10-A docs `#114`; CI `51988125008` `CI_GATE_GREEN`; `Q4_0` KV remains `EXPERIMENTAL` off-default; physical multi-GPU & non-local checkpoints `NOT_TESTED`; B.0 re-audit recorded in [`../research/z10b/b0-integrated-reaudit.md`](../research/z10b/b0-integrated-reaudit.md))
- **Backlog source:** [`../research/z10a/11-ranked-optimization-backlog.md`](../research/z10a/11-ranked-optimization-backlog.md) (consolidated through Z8/Z9: `Z10B-53..55` added, duplicates folded)
- **Prototype evidence branch (unmerged, never merge directly):** `sprint/z10a-prototypes` @ `8edfcea289c876d345b3ce63d06c20f27809e4c4`
- **Global integrator:** `z77` (`auto_merge_enabled: false`, `requires_user_approval: true`, `merge_method: rebase`, `ci_bypass_allowed: false` per `scratch/global-coordination/integration-queue.json`)

---

## 1. Core Architectural Mandate (`D-04` + `D-10`)

Z10-B treats **GGML as a reusable computation substrate, not as the authority over Zwaan's execution architecture**, and strictly separates **4 layers**:

```mermaid
flowchart LR
    S["1. Model Serialization (GGUF, SafeTensors, approved formats)"]
    Q["2. Quantization Representation (canonical numeric & block semantics)"]
    L["3. Internal Tensor Layout (read-only, hardware-adaptive repacked/tiled)"]
    E["4. Execution Strategy (dispatch, kernels, memory, scheduling, transfer)"]
    G["GGML Substrate (unmodified; reusable kernels where appropriate)"]
    Z["Zwaan-Owned Paths (native layouts, kernels, repacking, dispatch where measured better)"]

    S --> Q --> L --> E
    E --> G
    E --> Z
```

- **Format compatibility without engine inheritance:** Preserve GGUF and expand SafeTensors and other approved formats (coordinated with Z8) without inheriting originating engines' execution policies or mandatory downstream patches.
- **Read-only source guarantee:** Hardware-adaptive internal tensor representations NEVER modify original model files and NEVER silently degrade numerical quality.
- **Patch independence (`D-04`):** Prior `Z10B-40` Option A/B permanent-exception strategy is **rejected**. Target full removal of `engine/patches/ggml-cpu-q40-repack-pr33386.patch` and hidden patch dependencies via validated native alternatives on unmodified GGML — without accepting a performance regression, reintroducing `libllama` or mandatory `libgomp`, or creating a permanent GGML fork. Retain the accurately documented interim path until replacement passes validation; report any blocker explicitly rather than hiding a regression.
- **Objective:** Execute supported models more efficiently than originating engines (`llama.cpp`, `vLLM`, etc.) by selecting the best computation, memory, scheduling, and data movement strategy per hardware/workload combination, with explicit capability detection, safe fallbacks, and format-specific correctness validation.

---

## 2. Prerequisites & Required Merge Ordering

```mermaid
flowchart LR
    BASE["origin/main @ 6c909ff7"]
    Z77F["1. PR #110 (08afb971) MERGED"]
    Z77G["2. PR #111 (83f93657) MERGED"]
    Z9["3. Z9 PR #112 (3f462cbc) MERGED"]
    Z8["4. Z8 PR #113 (4ddafffc) MERGED"]
    Z10A["5. Z10-A docs PR (accepted, D-01..D-11)"]
    B0["Z10-B.0: Integrated Re-Audit"]
    B1["Z10-B.1: Correctness & Debt"]
    B2["Z10-B.2: Algos & Meta-Cache"]
    B3["Z10-B.3: Kernels, Formats & GGML Indep."]
    B4["Z10-B.4: Global Control & Stretch"]
    B5["Z10-B.5: Security, IP & Provenance"]
    B6["Z10-B.6: Validation & Benchmarks"]
    B7["Z10-B.7: Docs & Visibility (28 items)"]
    B8["Z10-B.8: RC & Stable Release Prep (16 gates)"]

    BASE --> Z77F --> Z77G --> Z9 --> Z8 --> Z10A --> B0
    B0 --> B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7 --> B8
```

- **Sequencing rules (prerequisites `#110`–`#113` completed; `Z10-B` still gated on explicit maintainer start approval per `D-09`):**
  1. **MERGED:** Z7.7 PR `#110` (`08afb971`) + PR `#111` (`83f93657`), Z9 PR `#112` (`3f462cbc`, `engine/CMakeLists.txt` `+4L`), Z8 PR `#113` (`4ddafffc`, consolidated CMake/CI after Z9, `Q4_0` KV `PPL 774.173` off-default, `Z10B-53..55` consolidated in backlog `11`).
  2. External HW kit `tools/validation/z9_external_hw_kit.py` is live on `main` via PR `#112`; physical multi-GPU & non-local checkpoints remain `NOT_TESTED`.
  3. ABI/dependency gates stay frozen at `47` symbols unless explicitly approved (`[ABI-APPROVAL-NEEDED #1/#2/#3]`, `RFC-Z9-ABI-01..04`, `RFC-Z9-DEP-01`).

---

## 3. Post-Z7.7 / Z8 / Z9 Mandatory Re-Audit Checklist

Before opening Phase `B.1+` PRs, diff merged `main` against `6c909ff7` across every `[RE-AUDIT AFTER Z7.7/Z8/Z9]` marker in [`01`](../research/z10a/01-architecture-atlas.md), [`01a`](../research/z10a/01a-atlas-control-plane-and-serving.md), and [`01b`](../research/z10a/01b-atlas-native-engine-and-backends.md):

- **Post-Z7.7:** `zwaand/src/{lock,api_models,inprocess_plan}.rs`, `zwaan-core/src/{config,command/mod,planner/{mod,native_plan,dense}}.rs`, `serving_ext.rs` (`default_pass()` `:155`), `zwaan_paged_kv_share.cpp:369-382` (`compat_digest`), `hw_discovery/mod.rs:640-642` & `zwaan_backend_loader.h:73-95` (`#69` still open).
- **Post-Z8:** `zwaan_gguf_loader.cpp` (`371L`, split + `zwaan_gguf_shards.cpp` `683L`), `zwaan_gguf_kv.cpp` (`436L`), `zwaan_arch_desc.cpp` (`687L`, split + `zwaan_arch_dense_moe_desc.cpp` `496L`), `zwaan_arch_hybrid_desc.cpp` (`508L`), `zwaan_arch_ops.cpp` (`331L`), `zwaan_tokenizer.cpp` (`712L`, split + `zwaan_tokenizer_pretok.cpp` `722L`, `zwaan_tokenizer_spm.cpp` `579L`, `zwaan_chat_template.cpp` `375L` — `Z10B-10` silent ChatML fallback **already fixed** at `zwaan_chat_template.cpp:288-291`), `zwaan_qwen2_lifecycle_seq.cpp` (`992L`), `zwaan_native_abi_lifecycle.cpp:344-347,509-512` (`678L`), `zwaan_paged_kv_caps.cpp:120`, `zwaan_{kv_cache,recurrent_state,recurrent_checkpoint,weight_loader,repack_loader,ple_storage}.cpp`, SafeTensors/format expansion contracts (`D-10`, zero SafeTensors code today), G5 legacy targets (`#43`), Rust `engine/*`/`capabilities`/`planner/*`/`config`/`vram_planner`, Python `zwaan/{_native_abi,native}.py`.
- **Post-Z9:** `include/zwaan_engine.h`, `zwaan_native_abi_exec.cpp:488`, `zwaan_paged_kv_{alloc,compact,migrate,seq,share}.cpp`, `zwaan_qwen2_graph.cpp`, `scheduler/{backend,types,policy,worker,core/*,prefix_cache/*}.rs`, `zwaand/src/{inprocess,inprocess_http,openai,api,api_models,auth,main}.rs`, `engine/CMakeLists.txt`, `tests/cpp/CMakeLists.txt`, and live Z9 handoff (`sprint/z9-integrated @ a05f0bf1`, `code: a0686222`, `CONDITIONAL GO`, `142/142` mgpu, `15/15` synthetic topologies, `47/47` ABI, physical multi-GPU `NOT_TESTED`) — re-audit new `zwaan_mgpu_*` and `zwaan-core/src/distributed/*` modules; Z9 independently confirmed `zwaan_qwen2_runner.cpp:263` vs `zwaan_qwen2_create.cpp:144-145` mixed-KV mismatch.

---

## 4. Common Verification Gate (Applies to EVERY Code PR)

1. **ABI gate:** `nm -D libzwaan_native_engine.so` == `EXACT_47_MATCH` vs `abi_symbols_47.txt` (unless versioned ABI bump approved).
2. **Link hygiene:** `ldd` / `/proc/<pid>/maps` confirms **`ZERO_LIBLLAMA`** and **`ZERO_LIBGOMP`** (mandatory `libgomp` prohibited).
3. **GGML-patch gate:** `0` new GGML patches; track progress toward full `pr33386` removal (`D-04`).
4. **Line-count gate:** Every touched/added file `< 1000L` (target `< 800L`).
5. **Rust / C++ / Python gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`; `ctest`, `test_zwaan_c99_abi`, `test_zwaan_paged_kv`, `ASan+UBSan+LSan`; format-specific correctness suites (`D-10`).
6. **Matched perf / parity / memory-safety / cross-platform gates:** `nootxlm` alternating A/B/A, Class 0 (`max_abs=0.0`) or Class 1/2 (`cos>=0.999` + KL/PPL), `safety_floor` 0 breaches, `swap_delta == 0`, Linux/Windows/macOS CI + explicit `NOT_TESTED` for unavailable physical HW.
7. **Hardware lock:** All heavy compiles and physical benchmarks serialized via `scratch/global-coordination/hw_lock.sh`.

---

## 5. Expanded 9-Phase Z10-B Roadmap (`Z10-B.0`..`Z10-B.8`)

### `Z10-B.0` — Integrated Architecture Re-Audit (`0` Production Code Changes)
- Diff merged `main` (post-Z7.7 + Z9 + Z8) against `6c909ff7`; update atlas deltas and verify `Z77-01..07` stayed closed.
- Document the **current interim `pr33386` CPU CI/release patch dependency** accurately across CI/build/docs (`D-04` interim honesty rule — do NOT claim "zero GGML patches" while it remains active).
- Inventory all format loaders/layouts/execution paths introduced by Z8 for `D-10` decoupling; re-audit residual-pressure, allocator-fragmentation, and observed-vs-enforced telemetry boundaries (`D-11`); confirm zero duplicate work against Z7.7/Z8/Z9.
- **Exit gate:** Re-audit delta doc signed off; exact file list & `wc -l` census updated.

### `Z10-B.1` — Correctness, Technical Debt and Algorithm Consolidation
- **Verified bugfixes (`Z10B-05..19`, `Z10B-29..31`):** Unified memory/PSI thresholds + C++ hysteresis + `validate()`, double NVML poll & `hwmon` fd cache, Optimus `select_gpu(None, None)`, `corrupt_seq_byte_for_test` guard + `migrate_all_tier` + `SchedulerFaultConfig`, `enable_mixed_kv_dtype` (`runner.cpp:263` vs `create.cpp:134-145`), `Z77-FAOFF-01` warning, `zwaand` `terminate`/`num_ctx`/Win keygen/`auth.rs` doc alignment, ChatML silent fallback (coord Z8 `#54`), paged KV lock/rollback + delta `KQ_mask` + rate-limited `dev_memory`, Windows `#69` `desktop_session` + CUDA 13.x DLL diagnostics, minor hygiene & `O(N²)`/hot-alloc cleanup, C ABI binding/telemetry parity (`Python 39→47`), OpenAI in-process param parity.
- **Hard-ceiling splits (`Z10B-20`, exact `b9894d9c` census):** `engine/mod.rs` (`1200L`), `v240_cross_vendor.rs` (`1177L`, test), `test_zwaan_z4_hybrid.cpp` (`1176L`, test), `z3_scheduler_suite.rs` (`1122L`, test), `test_zwaan_z43_moe_qsa.cpp` (`1005L`, test), `zwaan-cli/src/main.rs` (`1000L`), `zwaan_qwen2_lifecycle_seq.cpp` (`992L`), `config.rs` (`981L`), `bench.rs` (`955L`), `candidates_tests.rs` (`954L`), `native.py` (`901L`), plus any other file approaching `1000L` (e.g. Z9 `placement.rs` `976L`, `z9_distributed_foundations.rs` `966L`, `z9_external_hw_kit.py` `958L`); add `zwaan-cli/tests/`. *(Z8 PR `#113` already split `zwaan_gguf_loader.cpp` `371L`, `zwaan_arch_desc.cpp` `687L`, `zwaan_tokenizer.cpp` `712L`.)*
- **Consolidation & safe removal (`D-03`, `Z10B-28`, `Z10B-38`):** `zwaan_checked_math.h`, dedup `clamp_post_init_gpu_free_vram` & 6× FNV-1a, unify planner formulas, remove redundant code/abstractions **ONLY after verifying reachability, platform-specific `#ifdef`/`#[cfg]` guards, public API/ABI compatibility, and regression safety**; G5 legacy ARGUS/`libllama` retirement post-Z8 parity (`archive/pre-g5` tag first).
- **Exit gate:** Zero files `>=1000L`, Common Gate green, zero behavior regressions.

### `Z10-B.2` — Algorithmic Optimization and Meta-Adaptive Expert Cache
- **Approved Wave-2 candidates (`D-01`):**
  - `P4` (`Z10B-02`): `O(B·bs)` chained prefix attachment hashing + regression/mutation tests (`687×–782×` @ `32K`).
  - `P2` (`Z10B-01`, `Z10B-14`): Layer-aware `fair_rr` rotating promotion window + lazy LFU decay + sampled victim scan + warm-start rank fix.
  - Expert transfer optimization (`Z10B-21`, `Z10B-32`, `Z10B-33`): Pre-allocated `MoESplitPrefill` scratch + sparse scatter; clean-room `shadow_scratch` prefetch & `O_DIRECT` cold-tier opt-in evaluations.
  - Consumer-aware adaptive PLE (`Z10B-22`, **`CONDITIONAL GO`**): Gate `ggml_cont` on actual cross-device CPU consumers after scheduler partitioning; repeat `Gemma-4-E4B`, `Gemma-4-26B`, and `Qwen4` `ZWAAN_PLE_STORAGE=1` — **default ON strictly barred until matched A/B passes**.
- **NEW: Meta-Adaptive Expert Cache Policy Controller (`D-02`, `Z10B-01b`):**
  - Existing failed naive dynamic LRU stays **`NO-GO`**.
  - Design & evaluate dynamic policy selection/tuning across **all 9 policies**: static residency, LFU, LRU *(bounded candidate only)*, recency-frequency hybrid, cost-aware admission/eviction, layer-aware fair promotion, phase-specific prefill/decode policies, domain-profile initialization, adaptive residency.
  - Control **all 7 parameters**: recency/frequency weights, promotion budget, layer-level capacity distribution, minimum profitable reuse threshold, admission/eviction aggressiveness, cache capacity, transfer-vs-compute break-even.
  - Architecture: **reuse existing closed-loop controller** (`adaptive_control/`, `zwaan_residency.cpp`, `safety_floor.rs`) — zero conflicting control loops; bounded adaptation, hysteresis, minimum dwell time, safe fallback, explicit user overrides, low hot-path overhead.
  - Validation: compare empirically against static, LFU, LRU, fair RR, and existing adaptive baselines on **real routing traces**, **held-out (disjoint SHA-256) workloads**, and **physical end-to-end inference**. **Do NOT assume a more complex adaptive policy is automatically superior** — ship only policy/controller layers that measurably win.
- **Exit gate:** Matched A/B/A parity + hit-rate/H2D/E2E win + zero control-loop oscillation.

### `Z10-B.3` — Adaptive Kernels, Format Execution Independence and GGML Patch Independence
- **Approved HW probing & thread-pool candidates (`D-01`):**
  - `P3` (`Z10B-03`, `#29`): Unified multi-threaded LLC-exceeding DDR sweep + live pinned/pageable H2D/D2H + `4 KiB` latency PCIe probe bridged into Rust planner (`UMA` skip, `D3cold` no-wake).
  - `P1` (`Z10B-04`, `#33`, **`CONDITIONAL GO`**): Thread-pool `alignas(64)` + gated `notify_all`, `workers[0]` P-core affinity persistence, flat/non-SMT `poll` fix; match-verified before default ON.
- **Adaptive Kernel Dispatch & Bounded Autotuning (`D-05`, `Z10B-25`, `Z10B-26`):**
  - Modular backend contracts across CPU/CUDA/Metal/Vulkan/ROCm/UMA (no RTX 3050 Ti overfitting).
  - RFC `07`: `#34` shape-bucket keys + error-910 circuit breaker + `GRAPH_OPT` (`n_SM>=64`) + `warmup_prefill`; `#33` Win `>64` LP affinity, macOS QoS, BF16/AMX/SVE probes.
  - RFC `08`: SHA-256 HW/driver/runtime/power fingerprint, persistent `zwaan.autotune.profile.v1`, `T0/T1/T2` budgets, invalidation matrix, thermal taint gate (`>=92°C`), deterministic fallback, explicit overrides, Class 0/1/2 parity guardrails.
- **Format Compatibility & Execution Independence (`D-10`, `Z10B-40b`):**
  - Implement clean 4-layer internal boundaries: `Serialization -> Quantization Representation -> Internal Tensor Layout -> Execution Strategy`.
  - Preserve **GGUF**; integrate/align **SafeTensors** and other approved formats (with Z8 — zero duplicate loaders).
  - Enable quantization-specific Zwaan-owned execution paths, layouts, repacking, and dispatch independently of originating engine policies, permitting **hardware-adaptive internal representations** without modifying source model files or silently degrading numerical quality.
  - Explicit capability detection, safe fallbacks, and format-specific correctness validation on every path.
- **GGML Patch Independence Track (`D-04`, `Z10B-40`):**
  - Target **full removal** of `ggml-cpu-q40-repack-pr33386.patch` and any hidden patch dependency on **unmodified GGML substrate** — **without accepting a performance regression**.
  - Evaluate Zwaan-owned strategy across **all 11 axes**: (1) native weight layout & repacking, (2) CPU cache locality, (3) quantized compute paths, (4) hardware-adaptive kernel dispatch, (5) persistent thread pool behavior, (6) buffer ownership & lifetime, (7) file-backed vs anonymous memory, (8) memory amplification, (9) cold/warm execution, (10) CPU/GPU overlap, (11) quantization-specific execution.
  - Preserve GGML substrate; zero `libllama`; zero mandatory `libgomp`; no unnecessary permanent GGML fork.
  - **Gate:** Remove `pr33386` from all 6 CPU CI/release workflows + `scripts/build_backend.sh:162` **only after** matched numerical correctness, resource safety, `D-11` **Experiment C (Matched-Capacity Repacking)**, the 6-factor **falsifiable sequential-repacking hypothesis**, and performance validation pass (do NOT assume intrinsic amplification before measuring; default==repack-OFF is NOT proof of validated adaptive selection). If a superior non-regressing replacement cannot be established, retain the documented interim path and **report the blocker explicitly**.

### `Z10-B.4` — Global Adaptive Control and Heterogeneous Execution Consolidation
- Consolidate Rust (`adaptive_control`, `safety_floor`, `scheduler/policy`) and C++ (`zwaan_residency`, `zwaan_admission`, `Z10-B.2` Meta-Adaptive Expert Cache) into **one single authoritative closed-loop hierarchy** with zero conflicting feedback loops.
- **Sequence-Aware Adaptive Resource Management (`D-11`, `nootxlm` addendum — extend existing controller, zero competing controllers):**
  - Account for all 8 factors: residual pressure, RAM/VRAM/swap/compressed-memory trends, load/unload history, allocator fragmentation, file-backed vs anonymous residency, outstanding async transfers/allocations, reclamation/recovery latency, and next-workload predicted peak — distinguishing **immediately available** vs **post-reclamation expected** capacity.
  - Pre-admission actions (6): proceed normally, lower-memory strategy, trim optional caches, defer admission, reclaim engine-owned resources, or reject with actionable diagnostics. **Never** clear OS caches, disable swap, touch `sysctl`, or kill unrelated processes.
  - Maintain all 8 observed-vs-enforced safety distinctions (configured floors, predicted/observed violations, enforced limits, watchdogs, aborts, recovery outcomes, unobserved sampling gaps — *"a sampled measurement is not proof a floor was continuously maintained"*); add event-driven checks at critical allocation/transfer/model-transition boundaries and measure overhead & detection latency.
- **Performance stretch-target re-evaluation (`D-06`, `Z10B-36`):**
  - Keep **`40+` sustained decode tok/s** as stretch target.
  - Keep **`500+` prefill tok/s** as **exploratory stretch target** — re-evaluate PCIe roofline assumptions against **alternative execution strategies**, layer-major processing, batching, expert reuse, and transfer amortization (do NOT dismiss as universally impossible based solely on current streaming strategy).
- Clean-room opt-in deltas (`Z10B-34` indirect CUDA Graph MoE, `Z10B-35` asym KV + skip-prefetch) and approval-gated ABI hooks (`Z10B-27` `isolation_domain`, `#1` async migrate, `#3` persistent KV) strictly after maintainer ABI approval.
- **Exit gate:** Zero conflicting controllers, stability under memory/thermal pressure, honest measured deltas (no fabricated claims, no unsafe resource behavior).

### `Z10-B.5` — Security, IP Protection, License Integrity and Artifact Provenance (`D-07`, `Z10B-41..42`)
- Apache-2.0 core preservation (unrestricted free core engine; **Free Engine, Paid Expertise**).
- `LICENSE`/`NOTICE` and third-party attribution audit (incl. `MrDiyaRoy`, `nootxlm`, Benny Labs, `Shifu`, `pr33386` provenance).
- SPDX/REUSE metadata (`0/348` headers today), PR-time `cargo-deny` in `ci.yml`, CycloneDX/SPDX SBOM, complete source distribution & patch provenance (`MANIFEST.in`, `SECURITY.md` version sync, Docker base digest pins), signed future release tags (`git tag -s`), artifact provenance attestations (Sigstore / GitHub Actions), license compatibility verification (`cudart_static` linkage check), ruleset `29885886` split, counsel checklist.
- **Boundary:** Zero unilateral license/ownership changes, enforcement actions, or commercial launches.

### `Z10-B.6` — Full Validation and Matched Competitive Benchmarks (`Z10B-23..24`, `Z10B-37`, `Z10B-43..50`)
- Extend existing `#38` `nootxlm` protocol (`docs/benchmarks/nootxlm-matched-comparison-protocol.md`, zero duplication!) with turnkey 6-session `Z,R,Z,R,Z,R` harness + **Sequence Validation Experiments A–D** (`D-11`: A accumulated pressure `>=3` cold starts; B controlled recovery w/ explicit timeout failure; C matched-capacity repacking; D 8 mixed workload transitions), **13 sequence-level metrics** (separating measured/estimated/unavailable), raw/failed/aborted retention, community second-reader invite, and **`nootxlm` attribution** (sequence-condition hypothesis, controlled recovery experiment, observed-vs-enforced distinction).
- `#39` `2K–64K` long-context state-reuse suite (`8%` vs `100%` amortized economics) + live `BENNY-9.3` 4-way expert-residency sweep (strictly disjoint SHA-256 prompt sets).
- Matched `nootxlm` runs vs `FerrousLLM v0.4.1` Linux (`#72`) and `ik_llama.cpp` (pinned SHAs, matched GGUF SHA-256).
- External HW & Colab gate (`>=48 GB RAM` Qwen4 `#28/#27`, Win11 hybrid `#69`, `@Alias4D` `#96`, `8–80 GB`/multi-GPU `#42/#45`, Metal/Vulkan/ROCm/MI300X `#71`, local CUDA `12.8`); unavailable physical HW explicitly marked **`NOT_TESTED`**.
- Lane B/C upstream GGML PR submissions (`#33` barrier, `#35` FA FP16 accum, `#36` MMQ tail-zero, `#69 L6` MSVC `expf`, `#30` block-table FA RFC, `#34` `cudaEventQuery` deadline).

### `Z10-B.7` — Complete Documentation and Project Visibility Overhaul (`Z10B-51`)
All **28 mandatory deliverables** (strictly distinguishing **verified**, **experimental**, and **planned** features; **never** advertising synthetic multi-GPU results as physical benchmarks; **external publication requires explicit user approval**; explicitly documenting `D-11` sequence-aware resource safety, observed-vs-enforced sampling caveats, and `nootxlm` sequence benchmark attribution):
1. Complete `README` modernization (`README.md` / `README_TR.md`) · 2. Accurate architecture diagrams · 3. Installation & quickstart guides · 4. CLI reference · 5. Python API reference · 6. Native C ABI reference · 7. HTTP/OpenAI-compatible serving docs · 8. Supported model architecture matrix · 9. Supported format & quantization matrix · 10. Hardware/backend compatibility matrix · 11. Single-GPU, multi-GPU & distributed execution guides · 12. Adaptive planner & kernel dispatch docs · 13. Configuration reference · 14. Troubleshooting & diagnostics · 15. Benchmark methodology & reproducibility guides · 16. Verified benchmark results · 17. Security & resource safety docs · 18. Known limitations & `NOT_TESTED` matrix · 19. Developer & contributor guides · 20. License, attribution & provenance docs · 21. Migration guide & changelog · 22. Roadmap synchronization · 23. GitHub repo description, topics & discoverability review · 24. PyPI metadata & package docs · 25. Documentation website structure & search discoverability · 26. GitHub Discussions & community announcement drafts · 27. Hugging Face, Hacker News, Reddit, DEV & LinkedIn announcement drafts · 28. Accurate competitive positioning without unsupported superiority claims.

### `Z10-B.8` — Release Candidate, Final Release Readiness and Stable Release Preparation (`Z10B-52`)
All **16 mandatory release criteria + formal sequence-level resource safety gate (`D-11`)** (NO release with unresolved correctness or resource-safety blockers; unavailable physical HW marked **`NOT_TESTED`**; NO automatic version bump, tag creation, release publication, or external announcement without explicit user approval):
1. Clean reproducible builds · 2. Linux, Windows & macOS package validation · 3. CPU & available accelerator backend validation · 4. PyPI package validation · 5. Installation, upgrade & uninstall testing · 6. Artifact SHA-256 manifests · 7. SBOM & provenance attestations · 8. Signed release tag preparation · 9. External hardware & Colab validation · 10. Long-duration serving, resource-pressure & **formal `D-11` sequence-level resource safety gate (Experiments A–D)** · 11. Security regression testing · 12. Model correctness & matched performance matrices · 13. Release notes & migration docs · 14. Known limitations · 15. Rollback procedure · 16. Independent final verifier decision.

---

## 5b. Decision-to-Issue Mapping (`D-01`..`D-11` -> GitHub Issues & Phases)

| Decision | GitHub Issues / Refs | Z10-B Phase(s) | Backlog IDs |
|---|---|---|---|
| `D-01` | `#29`, `#33`, `#30`, `BENNY-9.3`, `BRANCH-PLE-01` | `Z10-B.2`, `Z10-B.3` | `Z10B-01..04`, `Z10B-21..22` |
| `D-02` | `BENNY-9.3`, `#29` | `Z10-B.2` | `Z10B-01b` (legacy LRU `NO-GO`) |
| `D-03` | `#30`, `#43`, `#45`, `#69`, `#96`, `#54` | `Z10-B.0`, `Z10-B.1` | `Z10B-05..20`, `Z10B-28..31`, `Z10B-38` |
| `D-04` | `#33`, `pr33386` | `Z10-B.0`, `Z10-B.3` | `Z10B-40` |
| `D-05` | `#29`, `#33`, `#34`, `#69` | `Z10-B.3` | `Z10B-25`, `Z10B-26` |
| `D-06` | `STRETCH-TARGETS` | `Z10-B.4` | `Z10B-36` |
| `D-07` | IP / provenance (`10`) | `Z10-B.5` | `Z10B-41`, `Z10B-42` |
| `D-08` | `#38`, `#39`, `#42`, `#45`, `#69`, `#71`, `#72`, `#96` | `Z10-B.6`–`Z10-B.8` | `Z10B-23..24`, `Z10B-37`, `Z10B-50..52` |
| `D-09` | Global integration queue (`z77`, `z8`, `z9`) | Pre-`Z10-B.0` | Execution gate |
| `D-10` | `#26`, `#27`, `#28`, `#32`, `#37`, `#51–#55`, `#96` | `Z10-B.3` | `Z10B-40b` |
| `D-11` | `#29`, `#38`, `#45`, `#96` (`nootxlm` addendum) | `Z10-B.0`, `B.3`, `B.4`, `B.6`, `B.7`, `B.8` | `Z10B-05b`, `Z10B-23`, `Z10B-40`, `Z10B-52` |

---

## 6. Non-Negotiable Guardrails

1. **NO auto-starting Z10-B.** Await Z7.7, Z8, and Z9 integration + explicit user start approval (`D-09`).
2. **NO `main` auto-merge, force push, version bump, tag creation, release publication, PyPI publish, or external announcement** without explicit user approval (`D-08`, `D-09`).
3. **NO C ABI mutations** (`include/zwaan_engine.h`, `47` frozen symbols) without explicit signed `[ABI-APPROVAL-NEEDED]` approval.
4. **NO permanent GGML fork, NO `libllama`, NO mandatory `libgomp`, NO hiding regressions** (`D-04`, `D-10`).
5. **NO unilateral license/ownership changes, enforcement actions, or commercial launches** (`D-07`).
6. **NO fabricating performance claims, quality compromises, unsafe resource behavior, or mislabeling synthetic multi-GPU as physical** (`D-06`, `D-08`).
7. **NO duplicating Z7.7/Z8/Z9 work** and **NO re-running rejected items** listed in [`11-ranked-optimization-backlog.md §4`](../research/z10a/11-ranked-optimization-backlog.md).
