# Z10-B.0 — Integrated Architecture Re-Audit (`6c909ff7` -> `b9894d9c`)

- **Canonical baseline:** `origin/main` @ `b9894d9c72d5bb536492a3b91015d87205f4bf1c` (tree `77636a8562a45ec7f4a3189dc3187b18890a5a8d`; PRs `#110`–`#114` merged; post-merge CI `51988125008` `CI_GATE_GREEN`)
- **Comparison base:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`0.1.0-beta.5`, Z10-A audited baseline; `104` files changed, `63` non-doc files, `+20,334 / -1,893` LOC across code/CI/tests)
- **Scope:** Read-only architecture re-audit (`0` production code changes); owned docs updated on `sprint/z10b-docs`.
- **Machine-readable reconciliation:** `scratch/z10b-results/b0/reconciliation_58.json` (`58/58` unique `Z10B-*` items, `35` open GitHub issues)
- **Epistemic labels:** `VERIFIED_REAL_MODEL` · `VERIFIED_SYNTHETIC` · `ANALYTICAL` · `EXPERIMENTAL` · `NOT_TESTED` · `HARDWARE_BLOCKED`
- **Hard invariants:** `47/47` frozen `T zwaan_*` C ABI (`include/zwaan_engine.h` untouched), `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `0` new GGML patches (interim `pr33386` documented honestly in §5 below).

---

## 1. Executive Summary of Deltas

| Finding Category | Count | Key Items |
| --- | ---: | --- |
| `Z77-01..07` stayed closed on `b9894d9c` | **7 / 7** | Verified directly in code/diffs (§2). `Z77-05` `default_pass()` `:155` nit remains tracked under `Z10B-17`. |
| `Z10B-*` already done in Z8 PR `#113` | **1** | **`Z10B-10`** (`apply_chat_template` silent ChatML fallback fixed in `engine/src/zwaan_chat_template.cpp:288-291`). |
| `Z10B-*` partially merged | **3** | `Z10B-20` (3 Z8 C++ files split; 11 listed/unlisted code+test targets + `zwaan-cli/tests/` remain), `Z10B-30` (`n_cpu_moe` + `P3` wired), `Z10B-17` (subset verified open). *(Plus `Z10B-08` remains `OPEN_ACTIVE` with clarified `scheduler/types.rs:687` path.)* |
| `Z10B-*` with shifted/OOB line refs | **9** | `Z10B-02`, `09`, `11`, `13`, `18` (`gguf_loader.cpp:942` -> `:347`), `19`, `22` (`qwen2_graph.cpp` `815L` -> `889L`), `26`, `29` (plus 5 external handoff JSON refs). |
| Unlisted files `>=1000L` found by census | **4** | `tests/cpp/test_zwaan_z4_hybrid.cpp` (`1176L`), `tests/cpp/test_zwaan_z43_moe_qsa.cpp` (`1005L`), `rust/crates/zwaan-core/tests/v240_cross_vendor.rs` (`1177L`), `rust/crates/zwaan-core/tests/z3_scheduler_suite.rs` (`1122L`). |
| Active `ggml-cpu-q40-repack-pr33386.patch` apply sites | **9** | Across **6** CPU CI/release workflows + `scripts/build_backend.sh:162` (`40` total exact filename hits in repo). **Zero-patch claim prohibited** until `D-04` clears (§5). |
| SafeTensors runtime code present | **0 hits** | GGUF remains the sole runtime loader in `engine/`, `rust/`, `zwaan/` (`D-10` target §4). |

---

## 2. Diff `6c909ff7..b9894d9c` Across `[RE-AUDIT AFTER Z7.7/Z8/Z9]` Markers & `Z77-01..07`

`docs/research/z10a/{01,01a,01b}*.md` carry `138` total `RE-AUDIT` lines (`35` in `01`, `67` in `01a`, `36` in `01b`). Cross-referencing the `63` non-doc files changed in `6c909ff7..b9894d9c` flags **`12` lines in `01`**, **`27` lines in `01a`**, and **`7` lines in `01b`** whose cited files moved or changed:

| Atlas Area | Changed Files (`6c909ff7..b9894d9c`) | Re-Audit Outcome (`ANALYTICAL` / code-inspected) |
| --- | --- | --- |
| **Z7.7 (`#110`–`#111`)** | `zwaand/src/{lock,api_models,inprocess_plan}.rs`, `zwaan-core/src/{config,command/mod,planner/{mod,native_plan}}.rs`, `golden_fixtures.rs`, `serving_ext.rs`, `zwaan_paged_kv_share.cpp` | All `7/7` Z7.7 fixes confirmed live; see table below. |
| **Z9 (`#112`, `3f462cb`)** | `engine/include_internal/zwaan_mgpu_*.h`, `engine/src/zwaan_mgpu_*.cpp`, `engine/tests/test_zwaan_z9_mgpu.cpp` (`853L`), `rust/crates/zwaan-core/src/distributed/*.rs` (`9` files), `tests/z9_*.rs`, `tools/validation/z9_external_hw_kit.py` (`958L`), `engine/CMakeLists.txt` (`+4L`) | Net-new multi-GPU & distributed foundations (`placement.rs` `976L`, `z9_distributed_foundations.rs` `966L`, `coordinator.rs` `848L`, `simulator.rs` `810L`). Synthetic only — physical multi-GPU remains `NOT_TESTED`. No ABI changes. |
| **Z8 (`#113`, `4ddafff`)** | `zwaan_gguf_{loader,shards,kv}.cpp`, `zwaan_arch_{desc,dense_moe_desc,hybrid_desc,mla,ops}.cpp`, `zwaan_quant_caps.{h,cpp}`, `zwaan_weight_loader.cpp`, `zwaan_tokenizer{,_pretok,_spm}.cpp`, `zwaan_chat_template.cpp`, `zwaan_native_abi_lifecycle.cpp`, `zwaan_qwen2_{create,graph}.cpp`, `tests/cpp/test_zwaan_z8_*.cpp`, `tools/validation/z8_*`, `ci.yml`, `nightly.yml` | Resolved `Z10B-10`, split 3 watchlist C++ files (`gguf_loader`, `arch_desc`, `tokenizer`), wired `n_cpu_moe` + `P3` (`206e52d`), added `prune_shared` (`bc24f90`), extracted `quantize.imatrix.*`, added `zwaan_quant_caps`. Introduced `Z10B-53..55` candidates; `Q4_0` KV remains `EXPERIMENTAL` off-default (`PPL 774.173`). |
| **Z10-A docs (`#114`, `b9894d9`)** | `docs/` only (`d4f8f6f..b9894d9`) | Recorded `D-01`..`D-11` ledger and expanded `Z10-B.0..B.8` roadmap. |

### `Z77-01..07` Regression Verification on `b9894d9c`

| ID | Verification Evidence on `b9894d9c` | Status | Label |
| --- | --- | --- | --- |
| `Z77-01` | `rust/crates/zwaand/src/lock.rs:89-102` retains `impl Drop for InstanceLock` calling `libc::flock(fd, libc::LOCK_UN)` with `EINTR` retry + unit test (`:154-162`). | `CLOSED` | `ANALYTICAL` (source-verified) |
| `Z77-02` | `config.rs:479-482` `ram_reserve_mib()`, `command/mod.rs:389,728-731`, `planner/mod.rs:254,294,603-665` `validate_explicit_ram_reserve()` + explicit GPU reserve conflict check, `planner/native_plan.rs:734,788-793` intact. | `CLOSED` | `ANALYTICAL` (source-verified) |
| `Z77-03` | `rust/crates/zwaan-core/tests/golden_fixtures.rs:89+` retains `#[cfg(windows)]` `FSCTL_SET_SPARSE` before `set_len`. | `CLOSED` | `ANALYTICAL` (source-verified; Windows CI `51970378615` prior) |
| `Z77-04` | `rust/crates/zwaand/src/api_models.rs:289-299` uses `next_cfg.effective_native_kv_cache_type()` when `engine_backend == "native"`. | `CLOSED` | `ANALYTICAL` (source-verified) |
| `Z77-05` | `serving_ext.rs` (`685L`, grew from `596L`) retains `MatchedZ6SingleReqGate` null-field enforcement (`:315-345`). **Remaining nit:** `default_pass()` still at `:155` (referenced by `:129`), kept under `Z10B-17`. | `CLOSED` (nit -> `Z10B-17`) | `ANALYTICAL` (source-verified) |
| `Z77-06` | `engine/src/zwaan_paged_kv_share.cpp:99,381` retains `&& a.compat_digest == b.compat_digest` in nested private fork match + `force_compat_digest_mismatch` fault hook. | `CLOSED` | `ANALYTICAL` (source-verified) |
| `Z77-07` | Commit `83f93657` (`z77-issue-reconciliation.md`, `z77-sprint-summary.md`, `post-alpha-backlog.md`, `release-strategy-v3.md`, `z7-architecture-contracts.md`) intact; live `gh issue list --state open --limit 50` returns exact count **`35`**. | `CLOSED` | `ANALYTICAL` (live `gh`/git verified) |

---

## 3. Exact `wc -l` Census (`>=800L` on `b9894d9c`)

Generated via `git ls-files -z | xargs -0 -r wc -l | awk '$2 != "total" && $1 >= 800' | sort -rn`.

### 3.1 Code, Header, Script & Test Files `>=1000L` (Hard-Ceiling Violations)

| Lines | Path | Note |
| ---: | --- | --- |
| `1200` | `rust/crates/zwaan-core/src/engine/mod.rs` | Tracked in `Z10B-20` -> `@core-debt` B.1 split |
| `1177` | `rust/crates/zwaan-core/tests/v240_cross_vendor.rs` | **Unlisted in `Z10B-20`** (test file; route for future split) |
| `1176` | `tests/cpp/test_zwaan_z4_hybrid.cpp` | **Unlisted in `Z10B-20`** -> `@cpp-engine` B.1 split |
| `1122` | `rust/crates/zwaan-core/tests/z3_scheduler_suite.rs` | **Unlisted in `Z10B-20`** (test file; route for future split) |
| `1005` | `tests/cpp/test_zwaan_z43_moe_qsa.cpp` | **Unlisted in `Z10B-20`** -> `@cpp-engine` B.1 split |
| `1000` | `rust/crates/zwaan-cli/src/main.rs` | At ceiling; tracked in `Z10B-20` -> `@core-debt` B.1 split + `zwaan-cli/tests/` (currently absent) |

*(Non-code/lock/patch/binary files `>=1000L`: `integrations/llama.cpp/argus.patch` `5639L`, `rust/Cargo.lock` `1466L`, `assets/branding/zwaan.png` & `org-profile-zwaan-labs/assets/branding/zwaan.png` `3215L` [binary], plus `24` archival JSON files under `docs/measurements/` ranging `1002L–16779L`.)*

### 3.2 Code, Header, Script & Test Files `800L–999L` (Watchlist)

| Lines | Path | Lines | Path |
| ---: | --- | ---: | --- |
| `992` | `engine/src/zwaan_qwen2_lifecycle_seq.cpp` | `873` | `engine/src/zwaan_qwen2_eval.cpp` |
| `981` | `rust/crates/zwaan-core/src/config.rs` *(was `975L` in roadmap)* | `863` | `engine/include_internal/zwaan_platform.h` |
| `976` | `rust/crates/zwaan-core/src/distributed/placement.rs` *(new Z9)* | `858` | `tools/validation/z8_eval_metrics.cpp` *(new Z8)* |
| `971` | `rust/crates/zwaan-core/tests/z7_scheduler_adaptive.rs` | `857` | `engine/src/zwaan_moe_streamer.cpp` |
| `966` | `rust/crates/zwaan-core/tests/z9_distributed_foundations.rs` *(new Z9)* | `856` | `tests/cpp/test_zwaan_expert_cache_gpu.cpp` |
| `958` | `tools/validation/z9_external_hw_kit.py` *(new Z9)* | `856` | `rust/crates/zwaand/src/inprocess_plan.rs` *(was `778L` in `01a`)* |
| `955` | `rust/crates/zwaan-cli/src/bench.rs` | `853` | `engine/tests/test_zwaan_z9_mgpu.cpp` *(new Z9)* |
| `954` | `rust/crates/zwaan-core/src/planner/candidates_tests.rs` | `851` | `rust/crates/zwaan-core/src/command/mod.rs` *(was `847L` in `01a`)* |
| `952` | `rust/crates/zwaan-core/src/planner/mod.rs` *(was `747L` in `01a`)* | `851` | `rust/crates/zwaan-cli/src/bench_report/native.rs` |
| `950` | `rust/crates/zwaand/tests/z7_serving_integration.rs` | `851` | `engine/src/llama_ref_lifecycle.cpp` *(G5 legacy `#43`)* |
| `944` | `rust/crates/zwaand/src/inprocess.rs` | `848` | `rust/crates/zwaan-core/src/distributed/coordinator.rs` *(new Z9)* |
| `931` | `rust/crates/zwaan-core/tests/z7_prefix_cache.rs` | `846` | `tools/validation/z8_model_matrix_harness.py` *(new Z8)* |
| `926` | `rust/crates/zwaan-core/src/planner/native_plan.rs` | `846` | `rust/crates/zwaan-core/src/scheduler/policy.rs` |
| `907` | `engine/tests/test_zwaan_z72_paged_kv.cpp` | `841` | `tools/packaging/cuda_substrate_cache.py` |
| `906` | `rust/crates/zwaan-cli/src/bench_report/sanitize.rs` | `838` | `rust/crates/zwaan-cli/src/bench_report/mod.rs` |
| `905` | `rust/crates/zwaan-core/src/planner/adaptive_cost.rs` | `838` | `engine/src/zwaan_ple_storage.cpp` |
| `901` | `zwaan/native.py` | `835` | `rust/crates/zwaan-core/src/adaptive_control/controller.rs` |
| `900` | `engine/src/zwaan_moe_split_hybrid.cpp` | `832` | `engine/src/zwaan_paged_kv_alloc.cpp` |
| `898` | `tests/cpp/test_zwaan_expert_cache.cpp` | `831` | `engine/include_internal/zwaan_admission.h` |
| `898` | `argus_cache/csrc/ggml_layer_prefill.cpp` *(G5 legacy `#43`)* | `830` | `rust/crates/zwaan-core/src/engine/ffi.rs` |
| `892` | `engine/src/zwaan_kv_cache.cpp` | `826` | `rust/crates/zwaan-core/src/hw_discovery/mod.rs` |
| `889` | `engine/src/zwaan_qwen2_graph.cpp` *(was `815L` in `01b`)* | `825` | `tests/cpp/test_zwaan_z8_arch_expansion.cpp` *(new Z8)* |
| `888` | `rust/crates/zwaan-core/src/gguf.rs` | `816` | `tools/validation/run.py` |
| `881` | `engine/src/zwaan_qwen2_create.cpp` *(was `879L` in `01b`)* | `810` | `rust/crates/zwaan-core/src/distributed/simulator.rs` *(new Z9)* |
| `880` | `rust/crates/zwaand/src/openai.rs` | `808` | `rust/crates/zwaan-core/tests/native_engine_live.rs` |
| `874` | `engine/src/zwaan_moe_split_prefill.cpp` | `807` | `engine/src/zwaan_recurrent_state.cpp` |
| `866` | `docs/measurements/v080-libargus-2026-10-27/bench_32k_bottleneck_audit.cpp` *(archival)* | `804` | `rust/crates/zwaan-core/src/hw_discovery/providers.rs` |
| `842` | `docs/measurements/v080-libargus-2026-10-27/bench_real_a3b_validation.cpp` *(archival)* | `804` | `rust/crates/zwaan-core/src/hw_discovery/gpu.rs` |
| `803` | `docs/measurements/v080-libargus-2026-10-27/bench_hetero_validation.cpp` *(archival)* | `802` | `rust/crates/zwaand/src/supervisor.rs` |

**Resolved from prior watchlist in Z8 PR `#113`:** `engine/src/zwaan_gguf_loader.cpp` (`966L` -> `371L` + `zwaan_gguf_shards.cpp` `683L`), `engine/src/zwaan_arch_desc.cpp` (`929L` -> `687L` + `zwaan_arch_dense_moe_desc.cpp` `496L`), `engine/src/zwaan_tokenizer.cpp` (`834L` -> `712L` + `pretok` `722L`, `spm` `579L`, `chat_template` `375L`). `docs/plans/z10a-z10b-implementation-roadmap.md` updated accordingly.

---

## 4. `D-10` 4-Layer Decoupling Inventory & `D-11` Telemetry / Boundary Map

### 4.1 `D-10` Inventory (Format Compatibility & Execution Independence)

| Layer (`D-10`) | Current Files on `b9894d9c` (`wc -l`) | Current Coupling / Gaps (`ANALYTICAL`) |
| --- | --- | --- |
| **1. Model Serialization** | `zwaan_gguf_loader.cpp` (`371L`), `zwaan_gguf_shards.cpp` (`683L`), `zwaan_gguf_kv.cpp` (`436L`), `zwaan_gguf_digest.cpp` (`485L`) | GGUF v2/v3 only (`v1` rejected; `split.*` supported; `quantize.imatrix.*` read-only). **Zero `safetensors` hits** in `engine/`, `rust/`, `zwaan/` — SafeTensors adapter is net-new (`Z10B-40b`). No container-agnostic header trait yet. |
| **2. Quantization Representation** | `zwaan_quant_caps.{h,cpp}` (`167L`/`459L`), `zwaan_kv_policy.h` (`185L`) | Strict weight/KV/compute separation + anti-amplification fail-closed guards live. `13` dtypes `VERIFIED_REAL_MODEL` on disk (`F32,F16,BF16,Q4_0,Q4_1,Q5_0,Q8_0,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,IQ4_NL`). `MXFP4` (`39`) `VERIFIED_SYNTHETIC` only (`mul_mat_id` unprobed); `NVFP4`/`F8_E4M3` fail closed non-scaled; `TQ1_0`/`TQ2_0` CPU-only. Still reads `enum ggml_type` directly rather than a Zwaan canonical quant descriptor. |
| **3. Internal Tensor Layout** | `zwaan_weight_loader.cpp` (`750L`), `zwaan_repack_loader.cpp` (`406L`), `zwaan_ple_storage.cpp` (`838L`), `zwaan_ple_io{,_platform}.cpp` (`442L`/`461L`) | Read-only source guarantee holds (zero on-disk mutation). Repack (`CPU_REPACK`, default OFF) delegates layout/execution to GGML `ggml-cpu` extra buffer types (currently tied to `pr33386` for `Q4_0`!). No Zwaan-owned repacked tensor layout contract yet (`D-04`/`Z10B-40`). |
| **4. Execution Strategy** | `zwaan_arch_{desc,dense_moe_desc,hybrid_desc,mla,ops}.cpp` (`687/496/508/348/331L`), `zwaan_qwen2_{graph,layer_major}.cpp` (`889/629L`), `zwaan_moe_split_{exec,graphs,hybrid,hybrid_graphs,prefill}.cpp` (`788/479/900/554/874L`), `zwaan_moe_streamer.cpp` (`857L`), `zwaan_mgpu_{topology,transfer,exec}.cpp` (`149/690/467L`) | Tight coupling to `ggml_tensor`/`ggml_backend_dev_t` inside graph builders & schedulers. `zwaan_tokenizer{,_pretok,_spm}.cpp` (`712/722/579L`) + `zwaan_chat_template.cpp` (`375L`) sit orthogonally (model-card contract). `Z10B-40b` should introduce clean `Format -> QuantDesc -> TensorLayout -> ExecStrategy` boundaries without duplicating loaders. |

### 4.2 `D-11` Residual-Pressure, Fragmentation & Observed-vs-Enforced Boundary Map

Inspected across `adaptive_control/`, `safety_floor.rs`, `telemetry/`, `scheduler/policy.rs`, `engine/include_internal/zwaan_admission.h`, and `engine/src/zwaan_residency.cpp`:

| `D-11` Factor / Distinction | Current State on `b9894d9c` (`ANALYTICAL`) | Gap for `Z10-B.4` (`Z10B-05b`) |
| --- | --- | --- |
| **Split-brain thresholds (`Z10B-05`)** | `controller.rs:96-103`: `psi_some_critical_enter=35.0`, `psi_full_critical_enter=15.0` vs `zwaan_admission.h:147`: `45.0` / `20.0`; elevated reserve margin `7/4` (`+75%`) in `zwaan_admission.h:162,170`. `controller.rs:128-155` `validate()` omits `critical >= elevated` and `critical_exit <= critical_enter` checks. | Unify single threshold source + add C++ hysteresis + close `validate()` gaps (`B.1`). |
| **Residual pressure between workloads** | **`0` hits** for `residual` across inspected control/admission/residency files. | Track cross-run residual RAM/VRAM/swap/PSI history inside existing `adaptive_control/`. |
| **RAM/VRAM/swap/compressed memory** | `zwaan_admission.h:47-62,149-158` separates `/proc/swaps` disk swap vs `zram` compressed RAM (`zram_compr_bytes`) + Windows commit + Darwin pressure. `safety_floor.rs:53-75,116-122` tracks Linux swap delta + PSI (sampled). | Unify Rust `zram`/compressed-memory visibility with C++ snapshot; distinguish **immediate** vs **post-reclamation** capacity. |
| **Allocator fragmentation** | `controller.rs:63-64,112` (`kv_frag_elevated_enter=0.35`), `scheduler/policy.rs` (`8` hits), `zwaan_admission.h` (`1` hit). | Extend beyond KV-only fragmentation to host allocator/repack & GPU pool fragmentation. |
| **File-backed vs anonymous residency** | `zwaan_residency.cpp:78-129,309-392` (`MADV_FREE`/`MADV_COLD`/`MADV_DONTNEED`, strictly engine-owned `DeviceOffloaded` / repacked / streaming ranges). | Record reclamation efficiency & latency per workload transition. |
| **Outstanding async transfers / allocs** | **`0` hits** for `in_flight\|outstanding\|async_transfer` in control/admission/residency files. | Expose pending DMA/staging bytes from `zwaan_paged_kv_migrate` / `zwaan_moe_streamer` / `zwaan_mgpu_transfer`. |
| **Watchdog & observed-vs-enforced safety** | **`0` hits** for `watchdog` in inspected control/admission/residency files; `safety_floor.rs` relies on sampled snapshots (cannot prove floor held between samples). | Add event-driven checks at allocation/transfer/load/unload boundaries + explicitly separate all `8` `D-11` distinctions (configured, predicted, observed, enforced, watchdog, aborted, recovery, unobserved intervals). |

---

## 5. Complete `ggml-cpu-q40-repack-pr33386.patch` Census (`D-04` Interim Honesty)

> **Policy Status (`D-04`):** `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (`67,395 B`, SHA-256 `9b1f8482839d0d8ec8a4fde5467b59a4d9e6818dd2c781d7bf3937d08be94fdb`, MIT + local `^0x08` nibble fix + stack buffer) **IS ACTIVELY APPLIED** in CPU CI/release workflows and `scripts/build_backend.sh`. **Do NOT claim "zero GGML patches" while it remains active.** (`Z8` and `Z9` added `0` new patches, and local Z6/Z7 benchmark substrate `scratch/z66-results/ggml-base` is unpatched.)

`git grep -n "ggml-cpu-q40-repack-pr33386.patch"` returns **`40` exact filename hits** (plus packaging `--patch-sha256` plumbing):

1. **Active CI / Release Apply Sites (`6` workflows, `9` apply lines):**
   - `.github/workflows/ci.yml`: L225, L401
   - `.github/workflows/macos-ci.yml`: L173, L584
   - `.github/workflows/publish-pypi.yml`: L114
   - `.github/workflows/release-macos.yml`: L174
   - `.github/workflows/release-windows.yml`: L112, L281
   - `.github/workflows/windows-ci.yml`: L99
2. **Local Build Script (`1` file, `2` hits):**
   - `scripts/build_backend.sh`: L162 (`CPU_REPACK_PATCH=...`), L168 (already-applied check inside L163-170 x86_64 guard).
3. **Cache-Key Patch Hash Plumbing (accepts empty or 64-hex):**
   - `tools/packaging/cuda_substrate_cache.py`: L321, L327, L353-354, L716, L769
   - `tools/packaging/windows_cuda_cache.py`: L162, L176, L194, L306, L351
4. **Live / Governance Docs Citing the Patch Filename:**
   - `CHANGELOG.md:8`, `THIRD_PARTY_LICENSES.txt:36`, `docs/architecture/z8-capability-matrix.md:5`, `docs/development/z77-sprint-summary.md:48`, `docs/plans/z10a-z10b-implementation-roadmap.md:35,135`, `docs/plans/z8-morning-handoff.md:65`, `docs/plans/z8-z9-z10a-handoff-notes.md:37`, `docs/roadmap/post-alpha-backlog.md:61`.
5. **Read-Only Corpus & Archival Hits:**
   - `docs/research/z10a/`: `00` (L77, L166+), `01`, `01b`, `02`, `03`, `04`, `04a`, `05`, `07`, `08`, `10` (L28, L42, L73), `11` (L93), `12` (L94), `README.md` (L14, L49).
   - `docs/measurements/z6-final-report/`: `REPORT.md` (`5` hits for `pr33386`), `provenance/*` (`14` hits across `SHA256SUMS.txt` and JSONL summaries — archival, do not mutate).
6. **Docs with Stale/Unqualified "zero GGML patches" Wording (Flagged for B.7 / Maintainer Sync):**
   - `docs/architecture/compatibility-expansion-policy.md:14`, `docs/architecture/z8-format-quant-contract.md:4`, `docs/architecture/z9-execution-and-distributed.md:22`, `docs/development/z6-sprint-summary.md:27`, `docs/development/z7-sprint-summary.md:36`, `docs/plans/z7-architecture-contracts.md:357,379`, `docs/plans/z9-final-handoff.md:152`. *(Note: `README.md` and `README_TR.md` have `0` hits for "zero GGML patches".)*

---

## 6. Benchmark Environment Transition (`low-power` -> `performance` + `max-fan`)

Source: read-only capture `scratch/z10b-results/b0/env_telemetry_performance_mode.json` (`captured_at_utc: 2026-12-26T18:30:36.411528+00:00`, OS power/turbo/swap/sysctl untouched).

| Setting | Historical (Pre-Z10-B) | Z10-B Baseline (`2026-12-26T18:30Z`) | Status / Comparability Note |
| --- | --- | --- | --- |
| `platform_profile` / `powerprofilesctl` | `low-power` *(user/transition report)*; **exact per-run logs `UNKNOWN`** | **`performance`** (choices: `low-power`, `balanced`, `performance`, `custom`) | Do **not** mix pre-Z10-B numbers directly with Z10-B perf runs; re-baseline on `performance`. |
| Fan mode / RPM | `UNKNOWN` (unrecorded in prior telemetry JSONs) | User-reported **`maximum_fan_speed`**; `fan_rpm_sysfs`: **`UNAVAILABLE`** | `fan_rpm_sysfs` is `HARDWARE_BLOCKED`/unavailable on this laptop firmware. |
| AC power | `UNKNOWN` (not logged in JSONs) | `ACAD = 1` (AC online) | — |
| CPU model / driver / gov / EPP | `i5-11300H` (`4P/8T`); gov/EPP `UNKNOWN` | `intel_pstate`, governor `powersave`, **EPP `performance`** | — |
| `intel_pstate/no_turbo` | `1` (`3.1 GHz` cap in `v080-k1-2026-09-27/README.md:85`); other runs `UNKNOWN` | **`1`** (`400–3100 MHz` scaling range; turbo disabled) | Matches v0.8.0 lock; idle clocks `400–3100 MHz`. |
| RAPL Package 0 (`PL1 / PL2`) | `UNKNOWN` | **PL1 `60 W`** (`27.984 s` window) / **PL2 `64 W`** (`2.44 ms` window) | Captured idle Package `46.0 °C` (Cores `46/35/45/35 °C`). |
| GPU power / clocks / VRAM | `RTX 3050 Ti` `SM86`; power limit `UNKNOWN` | Driver `620.85.02`, `P0`, `40.56 °C`, `12.08 W` idle, **`60.00 W` / max `90.00 W`**, SM `1117/2100 MHz`, Mem `6001/6001 MHz`, `11/3782/4096 MiB` | Idle `acpitz 51 °C`, `nvme 36.85 °C`, `iwlwifi 51 °C`. |
| Host RAM / Swap / Disk | `31 GiB` DDR4 (swap/avail varied by run) | `31 GiB` total (`23 GiB` avail, `22 GiB` buff/cache), Swap `4.5 GiB` (`1.6 GiB` used, `2.9 GiB` free); `/home` `255G` free (`72%`), `/tmp` `16G` free (`3%`) | Record pre/post deltas per `D-11`. |

---

## 7. Reconciliation Summary of All 58 `Z10B-*` Items vs 35 Open GitHub Issues

Full item-by-item machine-readable record: `scratch/z10b-results/b0/reconciliation_58.json` (`58` unique IDs: `Z10B-01..55` + `01b`, `05b`, `40b`).

### 7.1 High-Priority Routing Deltas for Active Z10-B Workers

| Item | Delta Found on `b9894d9c` | Status | Routing Note |
| --- | --- | --- | --- |
| **`Z10B-10`** | `zwaan_tokenizer.cpp` split to `712L` (`:776-832` OOB); `engine/src/zwaan_chat_template.cpp:288-291` now returns `{false, "unsupported chat template format..."}` when `detect_family_from_jinja(active) == ChatFamily::Unknown` (no silent ChatML fallback). | **`ALREADY_DONE`** | Skip duplicate fix in `@cpp-engine` B.1; keep only **`Z10B-55`** parity nits (`qwen2.5`/`SmolLM2`/`olmoe`). |
| **`Z10B-20`** | Z8 split `gguf_loader` (`371L`), `arch_desc` (`687L`), `tokenizer` (`712L`). Unlisted `>=1000L` test files discovered: `test_zwaan_z4_hybrid.cpp` (`1176L`), `test_zwaan_z43_moe_qsa.cpp` (`1005L`), `v240_cross_vendor.rs` (`1177L`), `z3_scheduler_suite.rs` (`1122L`). `config.rs` is `981L` (not `975L`). `zwaan-cli/tests/` absent. | **`PARTIAL_MERGED`** | `@core-debt` + `@cpp-engine` split remaining targets; log 2 Rust `>=1000L` test files for B.1 follow-up. |
| **`Z10B-02` / `Z10B-11`** | `zwaan_paged_kv_share.cpp` (`665L`, `+1L` from `Z77-06`): `attach_cached_prefix` starts `:454`; rollback bug at `:432-438` confirmed still open. | **`LINE_SHIFTED`** | Both open for `@cpp-engine`. |
| **`Z10B-08`** | `SchedulerFaultConfig` is in `rust/crates/zwaan-core/src/scheduler/types.rs:687` (clarified path); `corrupt_seq_byte_for_test` remains unguarded at `zwaan_recurrent_state.h:229` & `zwaan_recurrent_checkpoint.cpp:445`. | **`OPEN_ACTIVE`** | Active for `@core-debt` + `@cpp-engine`. |
| **`Z10B-09`** | `zwaan_qwen2_runner.cpp:263` (`cfg_.enable_mixed_kv_dtype && !cfg_.paged_kv`) still contradicts `zwaan_qwen2_create.cpp:134,144-146` (`881L`) and `zwaan_paged_kv_caps.cpp:81`. | **`LINE_SHIFTED`** | Confirmed open for `@cpp-engine` B.1. |
| **`Z10B-13`** | `rust/crates/zwaand/src/api_models.rs:239` (`440L`, `+5L` from `Z77-04`) still silently ignores `num_ctx < 4096`. | **`LINE_SHIFTED`** | Confirmed open for `@core-debt` B.1. |
| **`Z10B-17`** | `serving_ext.rs:155` `default_pass()`, `native_plan.rs:709`, `inprocess_plan.rs:481`, `zwaan_arch_desc.cpp:358` (`"in Z4.1b"`), `zwaan_qwen2_layer_major.cpp:156`, `zwaan_ple_io_platform.cpp:419-434`, `zwaan_native_abi_lifecycle.cpp:398-404`, `zwaan_native_abi_exec.cpp:339-341` all verified still open (`arch_desc.cpp:341` also cites `"in Z8.1"`). | **`PARTIAL_MERGED`** | Open; use updated file paths (`zwaan_arch_desc.cpp`, `zwaan_moe_split_hybrid.cpp`, `zwaan_qwen2_layer_major.cpp`, etc.). |
| **`Z10B-18`** | `zwaan_gguf_loader.cpp:942` 1 MiB scratch vector moved to **`engine/src/zwaan_gguf_loader.cpp:347`** (`std::vector<uint8_t> chunk(1ULL << 20);`). | **`LINE_SHIFTED`** | Active with updated line ref. |
| **`Z10B-22`** | `engine/src/zwaan_qwen2_graph.cpp` (`889L`, was `815L` after Z8 `#52` `prune_shared` at `:297,512,706,784`); PLE projection shifted to `:365-405`. | **`LINE_SHIFTED`** | Keep default OFF pending matched A/B. |
| **`Z10B-29`** | Disambiguate `scheduler/worker.rs` (`627L`) vs Z9 `distributed/worker.rs` (`627L`). `zwaan_native_abi_exec.cpp:382-384` still hardcodes `kv_mirror_cells = 0` & `p3_ready = false`. | **`LINE_SHIFTED`** | Active for `@core-debt` + `@cpp-engine`. |
| **`Z10B-30`** | `n_cpu_moe >= 0` & `ZWAAN_PREFILL_MODE_LAYER_MAJOR_P3` already merged (`206e52d`); `n_tensor_overrides` (`:344`), `adaptive_mtp` (`:509`), and MoE `PagedKvCache` (`zwaan_paged_kv_caps.cpp:120`) remain fail-closed. | **`PARTIAL_MERGED`** | Only remaining paths left. |
| **`Z10B-23/38/44/47/49`** | Reference `z77-to-z10a-issues.json` / `z77-to-z8-issues.json` which live outside git under `scratch/global-coordination/handoffs/`. | **`OPEN_ACTIVE`** / **`USER_APPROVAL_GATED`** | Clarify path when citing in B.6/B.7. |

### 7.2 Open GitHub Issues Count Check (`35` Open — Zero Closed Drift)

`gh issue list --state open --limit 50` on `2026-12-26` returns exact `35` open issues matching `Z77-07`:
`#18, #26, #27, #28, #29, #30, #31, #32, #33, #34, #35, #36, #37, #38, #39, #41, #42, #43, #44, #45, #49, #50, #51, #52, #53, #54, #55, #59, #60, #61, #68, #69, #71, #72, #96`.
Every issue is mapped in `scratch/z10b-results/b0/reconciliation_58.json`. No duplicate or unmapped issue gaps detected (`#18`, `#41`, `#49`, `#50`, `#60` are CI/packaging/policy items outside Z10-B code tracks, tracked cleanly under `Z10B-39`/`Z10B-41`).
