# Z10-A -> Z10-B Phased Implementation Roadmap (Deliverable 12)

> [!CAUTION]
> **DO NOT AUTO-START Z10-B.** This roadmap is a **proposal only**. Execution requires: (1) explicit maintainer **GO**, (2) maintainer approval & merge of Z7.7 PR-ready branches (`z77/stabilization @ 1f04b59`, `z77/governance-roadmap @ 049fa39`), (3) maintainer decision on the `ggml-cpu-q40-repack-pr33386.patch` policy (`Z10B-40`), and (4) post-Z8/Z9 merge re-audit deltas. **Zero auto-merge to `main`, zero unapproved ABI changes, zero unapproved GGML patches.**

- **Audited baseline:** `origin/main` @ `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`0.1.0-beta.5`, C ABI v1 `47` frozen `T zwaan_*` symbols, GGML pin `1579b02545274244eb159d204218d8dfab37baf0`)
- **Backlog source:** [`../research/z10a/11-ranked-optimization-backlog.md`](../research/z10a/11-ranked-optimization-backlog.md) (50 ranked items + 7 `ALREADY_IN_Z77_PR_READY` + 23 rejected/do-not-repeat)
- **Prototype evidence branch (unmerged, never merge directly):** `sprint/z10a-prototypes` @ `8edfcea289c876d345b3ce63d06c20f27809e4c4`
- **Global integrator:** `z77` (`auto_merge_enabled: false`, `requires_user_approval: true`, `merge_method: rebase`, `ci_bypass_allowed: false` per `scratch/global-coordination/integration-queue.json`)

---

## 1. Prerequisites & Required Merge Ordering

```mermaid
flowchart LR
    BASE["origin/main @ 6c909ff7"]
    Z77F["1. z77/stabilization @ 1f04b59 (7 commits, PR-ready)"]
    Z77G["2. z77/governance-roadmap @ 049fa39 (PR-ready)"]
    Z9["3. Z9 (sprint/z9-integrated, holds engine/CMakeLists.txt)"]
    Z8["4. Z8 (sprint/z8-integrated + additive CMake patch)"]
    RE["5. Post-Merge Z10-A Re-Audit Delta (diff vs 6c909ff7)"]
    P0["6. Z10-B Phase 0: Policy Decision & Gate Lock"]
    P1["Phase 1: Tier-1 Quick Wins PRs"]
    P2["Phase 2: Splits & Consolidation PRs"]
    P3["Phase 3: RFCs (07/08) & Benches (#38/#39)"]
    P4["Phase 4: IP, Provenance & Supply Chain"]
    P5["Phase 5: External HW, Lane B/C & Stretch"]

    BASE --> Z77F --> Z77G --> Z9 --> Z8 --> RE --> P0
    P0 --> P1 --> P2 --> P3 --> P4 --> P5
```

**Sequencing rules (from live coordination state):**
1. **`z77/stabilization` -> `z77/governance-roadmap` first:** Closes `lock.rs`, `READY_UNEXPECTED`, `#81`, `#68`, `serving_ext.rs` scrub/digests, `paged_kv_share` `compat_digest`, and planner NaN/Inf/neg guards (`ALREADY_IN_Z77_PR_READY`). Do **not** re-implement them in Z10-B.
2. **CMake ownership sequencing (`z8-to-z77-cmake-001` / `z77-to-z8-cmake-001-reply`):** `z9:z9-cpp-wire` holds active claim on `engine/CMakeLists.txt` and `tests/cpp/CMakeLists.txt`. Global integrator `z77` sequences **Z9 first**, then reconciles Z8's minimal additive CMake entries (`zwaan_tokenizer_pretok.cpp`, `zwaan_tokenizer_spm.cpp`, `zwaan_chat_template.cpp`, `zwaan_gguf_shards.cpp`, `zwaan_quant_caps.cpp`, `zwaan_arch_dense_moe_desc.cpp`, `zwaan_arch_mla.cpp`, `test_zwaan_z8_*`).
3. **ABI approval gates stay frozen** across Phases 0–4 unless explicitly signed off by maintainer:
   - `[ABI-APPROVAL-NEEDED #1]` async DMA `zwaan_kv_migrate_seq` (`zwaan_native_abi_exec.cpp:488`)
   - `[ABI-APPROVAL-NEEDED #2]` `isolation_domain` / `seal_seq_prefix` / `attach_cached_prefix` (`zwaan_paged_kv_share.cpp:294-466`)
   - `[ABI-APPROVAL-NEEDED #3]` persistent disk KV/hybrid save/load (`zwaan_state_compat.h`, blocked on `#26/#27` + Z8)
4. **Hard stop before Phase 1:** Maintainer chooses `pr33386` policy (`Z10B-40`): **(A)** formalize narrow CPU-only exception for MIT PR `#33386` + `^0x08` fix, **(B)** upstream & rebase GGML, or **(C)** drop patch from CPU CI/release workflows.

---

## 2. Post-Z7.7 / Z8 / Z9 Mandatory Re-Audit Checklist

Before opening **any** Z10-B Phase 1+ PR, diff merged `main` against `6c909ff7` and re-verify every boundary marked `[RE-AUDIT AFTER Z7.7/Z8/Z9]` in [`01`](../research/z10a/01-architecture-atlas.md), [`01a`](../research/z10a/01a-atlas-control-plane-and-serving.md), and [`01b`](../research/z10a/01b-atlas-native-engine-and-backends.md):

- **Post-Z7.7 (expected resolved — confirm no regressions):**
  - `rust/crates/zwaand/src/{lock,api_models,inprocess_plan}.rs` (`InstanceLock::Drop`, `num_ctx < 4096`, `planned_vram_reserve_bytes`)
  - `rust/crates/zwaan-core/src/{config,command/mod,planner/mod,planner/native_plan,planner/dense}.rs` (`READY_UNEXPECTED`, NaN/Inf/neg guards)
  - `rust/crates/zwaan-cli/src/bench_report/serving_ext.rs` (check whether `default_pass()` `:155` & `MatchedZ6SingleReqGate` `:323-334` still need fixes)
  - `engine/src/zwaan_paged_kv_share.cpp:369-382` (`compat_digest` in `matches_non_domain` from `63f97d4`)
  - `rust/crates/zwaan-core/src/hw_discovery/mod.rs:640-642` & `zwaan_backend_loader.h:73-95` (`#69` NOT in `1f04b59` — confirm still open)
- **Post-Z8 (verify new modules, line counts, G4 MoE & G5 retirement):**
  - `engine/src/zwaan_gguf_loader.cpp` (`966L` — confirm `zwaan_gguf_shards.cpp` extraction brought it `<800L`) & `zwaan_gguf_kv.cpp` (`#51/#55` metadata)
  - `engine/src/zwaan_arch_desc.cpp` (`929L`), `zwaan_arch_hybrid_desc.cpp`, `zwaan_arch_ops.cpp` (`#26/#27/#51/#52/#53/#55`, `prune_shared`, stale messages `:357,398`)
  - `engine/src/zwaan_tokenizer.cpp` (`834L` — re-check ChatML fallback `:776-832` vs Z8's `zwaan_chat_template.cpp` & `#54`!)
  - `engine/src/zwaan_qwen2_lifecycle_seq.cpp` (`992L` — verify split & Qwen4 `pp=2080` state paths `#27`)
  - `engine/src/zwaan_native_abi_lifecycle.cpp:343-346,500-507,530` & `zwaan_paged_kv_caps.cpp:120` (G3 dense guards vs `#28/#96` G4 MoE ABI)
  - `engine/src/{zwaan_kv_cache,zwaan_recurrent_state,zwaan_recurrent_checkpoint}.cpp` (`#27/#32`, `corrupt_seq_byte_for_test`)
  - `engine/src/{zwaan_weight_loader,zwaan_repack_loader,zwaan_ple_storage}.cpp` (`#28/#37`, `BRANCH-PLE-01` `f2b3614`)
  - `rust/crates/zwaan-core/src/{engine/{mod,ffi,types},capabilities,planner/{native_contract,native_plan,moe,dense,adaptive,ple_cost},config,vram_planner}.rs` & `zwaan/{_native_abi,native}.py` (`#26/#28/#37/#43/#96`)
  - Legacy G5 retirement targets (`#43`): `llama_ref_*`, `argus_abi_compat.cpp`, `include/argus_engine.h`, `argus_cache/csrc/`, `integrations/llama.cpp/argus.patch`, `ARGUS_*` env/aliases
- **Post-Z9 (verify ABI gates, serving parity & paged KV):**
  - `include/zwaan_engine.h` (re-check symbol count if any `[ABI-APPROVAL-NEEDED #1/#2/#3]` was approved; update `abi_symbols_47.txt` baseline ONLY with approval!)
  - `engine/src/zwaan_native_abi_exec.cpp:488`, `engine/src/zwaan_paged_kv_{alloc,compact,migrate,seq,share}.cpp`, `zwaan_qwen2_graph.cpp` (`#30/#31`, dense `KQ_mask`, `Z77-FAOFF-01`)
  - `rust/crates/zwaan-core/src/scheduler/{backend,types,policy,worker,core/{lifecycle,plan,step},prefix_cache/*}.rs` (`#30/#45`)
  - `rust/crates/zwaand/src/{inprocess,inprocess_http,openai,api,api_models,auth,main}.rs` (`isolation_domain`, OpenAI params parity `#44/#45`)
  - `engine/CMakeLists.txt` & `tests/cpp/CMakeLists.txt` (reconciled Z9+Z8 targets)
  - **Live Z9 handoff snapshot (`2026-12-26T15:50Z`, `handoffs/z9-to-z77-integration-handoff.json` & `z9-to-z8-moe-contract-handoff.json`):** `sprint/z9-integrated @ a05f0bf1` (`code: a0686222`) reached `completed_pr_ready` / `CONDITIONAL GO` (`142/142` mgpu, `15/15` synthetic topologies, `47/47` ABI, `ZERO_LIBLLAMA`/`ZERO_LIBGOMP`, physical multi-GPU `NOT_TESTED`). Re-audit new `zwaan_mgpu_*` and `zwaan-core/src/distributed/*` modules post-merge; Z9 independently confirmed the `zwaan_qwen2_runner.cpp:263` vs `zwaan_qwen2_create.cpp:144-145` mixed-KV mismatch and kept `ABI-GATE-01/02/03`, `RFC-Z9-ABI-04`, and `RFC-Z9-DEP-01` unchanged.

---

## 3. Common Verification Gate (Applies to EVERY PR Below)

Unless a PR table row narrows/expands it, every code PR MUST pass **all** gates before human review:
1. **ABI gate:** `nm -D libzwaan_native_engine.so` == `EXACT_47_MATCH` vs `abi_symbols_47.txt` (unless maintainer approved a versioned ABI bump).
2. **Link hygiene:** `ldd` / `/proc/<pid>/maps` confirms **`ZERO_LIBLLAMA`** and **`ZERO_LIBGOMP`**.
3. **GGML-patch policy gate:** Matches maintainer's Phase 0 `Z10B-40` decision (`0` new patches to `1579b02`).
4. **Line-count gate:** Every touched/added file `< 1000L` (target `< 800L`).
5. **Rust gates (if Rust touched):** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`.
6. **C++ & PagedKV gates (if C++ touched):** `ctest` + `test_zwaan_c99_abi` + `test_zwaan_paged_kv` (479/0+ baseline) + `ASan+UBSan+LSan` on modified unit tests.
7. **Perf / parity gate (for hot-path PRs):** `nootxlm` alternating A/B/A (`Z,R,Z,R,Z,R` or interleaved binary A/B), `max_abs=0.0` (Class 0) or `cos>=0.999` + KL/PPL (Class 1/2), `safety_floor` 0 breaches, `swap_delta == 0`.
8. **Hardware lock:** All heavy compiles/benchmarks run via `scratch/global-coordination/hw_lock.sh`.

---

## 4. Phased PR Split (Detailed)

### Phase 0 — Post-Merge Re-Audit & Policy Lock (`0` Production Code Changes)

| PR | Scope (`Z10B` IDs) | Files | Tests / Gate | Rollback | HW Tier |
|---|---|---|---|---|---|
| `PR-0.1` | Re-audit delta report vs `6c909ff7` + **`pr33386` policy decision (`Z10B-40`)** + update CI wording ("zero CUDA/core GGML patches; CPU-only MIT PR `#33386`") + check `Z77-05` `default_pass()` | `docs/research/z10a/*`, `docs/development/*`, `AGENTS.md` (if approved), CI policy doc | Doc link check; maintainer sign-off recorded | `git revert` | None |

### Phase 1 — Tier-1 Quick Wins (Zero ABI, Zero New GGML Patch)

| PR | Scope (`Z10B` IDs) | Primary Files | Tests & Extra Verification | Rollback | HW Tier |
|---|---|---|---|---|---|
| `PR-1.1` | **`fair_rr` rotating promotion window + lazy LFU decay + sampled victim scan** (`Z10B-01`, `Z10B-14`) | `engine/src/zwaan_expert_cache_lfu.cpp`, `engine/include_internal/zwaan_expert_cache.h`, `engine/src/zwaan_expert_cache.cpp:628` | `test_zwaan_expert_cache{,_gpu,_hardening_gpu}`, live `Gemma-4-26B` + `OLMoE` `nootxlm` A/B/A (expect bit-exact parity, cold hit jump, lower H2D) | Flag `lfu_fair_layer_rr=false` or `git revert` | CPU + SM86 |
| `PR-1.2` | **P4 `O(B·bs)` chained prefix attach + `fork_seq_prefix` rollback / `migrate` lock fixes** (`Z10B-02`, `Z10B-11`) | `engine/src/zwaan_paged_kv_share.cpp`, `engine/src/zwaan_paged_kv_migrate.cpp` | `test_zwaan_paged_kv` (add `32K` scaling test & mid-prefix mutation reject + `TSan`/lock test), verify `compat_digest` (`63f97d4`) preserved | `git revert` | CPU + SM86 |
| `PR-1.3` | **P3 unified `4 MiB` H2D/D2H + pageable + `4 KiB` latency + `16×L3` MT DDR probe + Rust bridge** (`Z10B-03`, `#29`) | `engine/include_internal/zwaan_adaptive_exec.h`, `rust/crates/zwaan-core/src/hw_discovery/{gpu,bandwidth}.rs`, `zwaan-cli/src/inspect_plan.rs` | `memcmp==0` roundtrip, UMA skip & D3cold no-wake unit tests, warm budget `<50 ms`, `rel_iqr` fallback test | Flag `--no-probe-pcie` / `pcie_bw_measured=false` | CPU + SM86 (UMA/Gen4 `NOT_RUN`) |
| `PR-1.4` | **P1 `workers[0]` P-core affinity persistence + flat/non-SMT `poll` fix** (`Z10B-04`, `#33`) | `engine/include_internal/zwaan_cpu_threadpool.h`, `engine/src/zwaan_qwen2_eval.cpp:233-235` | `test_zwaan_cpu_threadpool`, mock flat-CPU (`phys==logical`) test, `Gemma-4-26B` `t=4` pin A/B/A (`max_abs=0.0`, `p99`) | `ZWAAN_CPU_TP_POLL` / `pin_decode_p_cores=false` | Linux Ice Lake (Win/macOS `NOT_RUN`) |
| `PR-1.5` | **Unified memory/PSI threshold schema + C++ hysteresis + `validate()` + Optimus `select_gpu` + double-NVML/hwmon cache** (`Z10B-05`, `Z10B-06`, `Z10B-07`) | `controller.rs`, `zwaan_admission.h`, `planner/mod.rs`, `adaptive_cost.rs`, `ple_cost.rs`, `safety_floor.rs`, `telemetry/gpu.rs`, `scheduler/hardware.rs`, `zwaan_platform.h`, `zwaan_qwen2_eval.cpp` | Sync Rust/C++ threshold parity test, Optimus mock iGPU+dGPU test, NVML call-count test (`1` not `2`), `z7_closed_loop_adaptation` | `git revert` | CPU (+ Linux `/sys` hwmon) |
| `PR-1.6` | **Hardening & small bugfix batch**: `corrupt_seq_byte_for_test` guard, `migrate_all_tier`, `SchedulerFaultConfig`, `enable_mixed_kv_dtype` (`runner.cpp:263`), `Z77-FAOFF-01` warning, `zwaand` `terminate`/`num_ctx`/`auth` docs/Win keygen (`Z10B-08`, `Z10B-09`, `Z10B-13`, `Z10B-16`) | `zwaan_recurrent_checkpoint.cpp`, `zwaan_qwen2_runner.cpp`, `scheduler/types.rs`, `zwaand/src/{main,api_models,request_id,supervisor,auth}.rs` | `nm` release symbol check (no `corrupt_seq_byte_for_test`), `z7_serving_integration`, `mixed_kv_dtype`, `FA=OFF` warning test | `git revert` | CPU + SM86 |
| `PR-1.7` | **Windows `#69` `desktop_session` + CUDA 13.x DLL diagnostics** (`Z10B-12`) | `hw_discovery/mod.rs`, `zwaan_backend_loader.h`, `zwaan/native.py`, `command/binary.rs`, `tools/packaging/build_windows_zip.py` | Mock Win32 session & `*_13.dll` dir tests; Windows CI green | `git revert` | CI Win + physical Win11 (`#69`) |
| `PR-1.8` | **ChatML fallback fix** (`Z10B-10`, post-Z8 `#54`) + **paged delta `KQ_mask` / rate-limit `dev_memory`** (`Z10B-15`, post-Z9) | `zwaan_tokenizer.cpp` (or Z8 `zwaan_chat_template.cpp`), `zwaan_qwen2_eval.cpp` | Negative template tests (Llama-3/Gemma-4 fail closed), `test_zwaan_paged_kv` delta mask parity (`0.00000000`) | `git revert` | CPU + SM86 |
| `PR-1.9` | **Minor verified bug/hygiene & `O(N²)` / hot-alloc cleanup** (`Z10B-17`, `Z10B-18`, `Z10B-19`) — split into 2 small PRs (Rust vs C++) | `ffi.rs:660`, `native_plan.rs:709`, `inprocess_plan.rs:481`, `p3_profiles.rs:188`, `trie.rs`, `prefix_cache/mod.rs`, `repack_loader.cpp`, `residency.cpp`, `ple_storage.cpp`, `sampling.cpp`, `tokenizer.cpp`, `kv_cache.cpp`, `paged_kv_{alloc,compact}.cpp`, `buffer_pool.cpp`, `policy.rs`, `core/*` | Unit tests for atomic `p3_profiles`, `bw_factor`, Aho-Corasick exact token match, `ASan/UBSan` | `git revert` | CPU |

### Phase 2 — Structural Consolidation & `<1000L` File Splits

| PR | Scope (`Z10B` IDs) | Primary Files | Tests & Extra Verification | Rollback | HW Tier |
|---|---|---|---|---|---|
| `PR-2.1` | **Hard-ceiling Rust splits + `zwaan-cli/tests`** (`Z10B-20`): `engine/mod.rs` (`1200L`), `main.rs` (`1000L`), `config.rs` (`975L`), `bench.rs` (`955L`), `candidates_tests.rs` (`954L`), `native.py` (`901L`) | Split into cohesive submodules (`engine/{handle,model,context,tokenize,sampling}.rs`, `cli/{process,dispatch}.rs`, etc.) | Zero behavior change; add `zwaan-cli/tests/` smoke integration; verify all files `<850L` | `git revert` | CPU |
| `PR-2.2` | **Hard-ceiling C++ splits** (`Z10B-20`): any file still `>=950L` after Z8 (`zwaan_qwen2_lifecycle_seq.cpp`, `zwaan_gguf_loader.cpp` if not already split) | Split seq/prefix/migrate vs eval_batch; update `engine/CMakeLists.txt` | Full C++ ctest + `47/47` ABI | `git revert` | CPU + SM86 |
| `PR-2.3` | **`MoESplitPrefill` persistent scratch + sparse scatter** (`Z10B-21`) | `engine/src/zwaan_moe_split_prefill.cpp` | `test_zwaan_expert_cache_gpu`, `nootxlm` prefill A/B/A (`OLMoE` & `Gemma-4-26B`), `memcheck=0` | Flag to monolithic fallback | CPU + SM86 |
| `PR-2.4` | **`PLE` consumer-aware gate** (`Z10B-22`) — **default OFF until cross-model proof** | `engine/src/zwaan_qwen2_graph.cpp:374-379` (from `de24c4c` concept) | Repeat `Gemma-4-E4B`, `Gemma-4-26B`, `Qwen4` `ZWAAN_PLE_STORAGE=1`, `full_ngl99` (`0` extra `cpy_scalar`!) | `ZWAAN_PLE_CONT=0` | SM86 (`>=48G` for Qwen4) |
| `PR-2.5` | **Shared helpers & planner consolidation** (`Z10B-28`): `zwaan_checked_math.h` (7 files), `clamp_post_init_gpu_free_vram`, 6× FNV-1a, `vram_planner` facade, `MoESplit*` bounce elimination | C++ `engine/include_internal/zwaan_checked_math.h` + Rust `planner/*` | Overflow unit tests, golden planner fixtures exact match, zero duplicate helper regressions | `git revert` | CPU + SM86 |
| `PR-2.6` | **C ABI v1 binding/telemetry parity + G4 MoE ABI wiring** (`Z10B-29`, `Z10B-30`, `Z10B-31` post-Z9) | `zwaan/{_native_abi,native}.py`, `zwaan_native_abi_{lifecycle,exec}.cpp`, `zwaan_paged_kv_caps.cpp`, `scheduler/backend.rs`, `worker.rs`, `inprocess_http.rs` | Python `47/47` ctypes test, `OLMoE` `bench --share`, OpenAI `400` fail-closed test, `zwaand` graceful drain | `git revert` | CPU + SM86 |
| `PR-2.7` | **G5 legacy ARGUS / `libllama` retirement** (`Z10B-38`, `#43`, **ONLY after Z8 parity sign-off**) | Delete `argus_cache/csrc/`, `llama_ref_*`, `argus_abi_compat.cpp`, `include/argus_engine.h`, `integrations/llama.cpp/argus.patch`, `ARGUS_*` fallbacks | Independent oracle matrix green; CI workflows clean; `47/47` ABI untouched | Tag `archive/pre-g5` before deletion | Full CI |

### Phase 3 — Adaptive Dispatch (`07`), Bounded Autotuning (`08`), Benchmarks (`#38`/`#39`) & Clean-Room Prototypes

| PR | Scope (`Z10B` IDs) | Primary Files | Tests & Extra Verification | Rollback | HW Tier |
|---|---|---|---|---|---|
| `PR-3.1` | **Turnkey `#38` `nootxlm` 6-session `Z,R,Z,R,Z,R` harness** (`Z10B-23`) | `tools/bench/` or `zwaan-cli/src/bench_nootxlm.rs` + `serving_ext.rs` | Emit `cold_mode`, recursive RSS/PSS, thermal/clock, early-EOS, first-diff; invite `@nootxlm` second-reader run | Standalone tool | CPU + SM86 |
| `PR-3.2` | **`#39` `2K–64K` long-context state-reuse suite + live `BENNY-9.3` 4-way sweep** (`Z10B-24`) | `tools/bench/` + `zwaan_expert_cache*` opt-in stats | Disjoint SHA-256 digests enforced; emit `8%` vs `100%` amortized TTFT; mark unrun VRAM tiers `NOT_RUN` | Standalone tool | SM86 (+ large RAM/VRAM) |
| `PR-3.3` | **Adaptive Kernel Dispatch RFC Phase 1–2** (`Z10B-25`): `#34` shape buckets + error-910 circuit breaker + `GRAPH_OPT` (`n_SM>=64`) + `warmup_prefill`; `#33` Win `>64` CPU `SetThreadGroupAffinity`, macOS QoS, `BF16/AMX/SVE` probe | `zwaan_qwen2_graph.cpp`, `zwaan_platform.h`, `zwaan_cpu_isa.cpp`, `hw_discovery/{isa,affinity,windows_cpu}.rs` | `compute-sanitizer memcheck/racecheck` on buckets, synthetic `>64` CPU / flat / D3cold / `cpuid_lied` tests | `--no-adaptive-dispatch` | CPU + SM86 (+ Win `>64`, macOS `NOT_RUN`) |
| `PR-3.4` | **Bounded Autotuning RFC Phase 1–3** (`Z10B-26`): SHA-256 HW/driver/runtime/power fingerprint, `zwaan.autotune.profile.v1`, `T0/T1/T2`, thermal taint gate (`>=92°C`), Class 0/1/2 parity gates | `hw_discovery/mod.rs`, `zwaan-core/src/autotune/` (new), `zwaan-cli/src/tuner/` | Invalidation matrix (driver/GGML/CUDA `12.8` vs `13.5`/power/corrupt), `--no-autotune` parity, thermal-taint abort test | `--no-autotune` / `ZWAAN_AUTOTUNE=0` | CPU + SM86 |
| `PR-3.5` | **Clean-room deltas (1 PR each, opt-in gated)**: `CF-02` `shadow_scratch` (`Z10B-32`), `CF-01` cold-MoE `O_DIRECT` (`Z10B-33`), `CF-03` indirect CUDA Graph MoE (`Z10B-34`), `CF-17/18/09` asym KV + skip-prefetch (`Z10B-35`) | `zwaan_expert_cache*`, `zwaan_weight_loader.cpp`, `zwaan_qwen2_graph.cpp`, `zwaan_kv_cache.cpp` | Isolated `nootxlm` A/B/A (`>=3%` win or drop!), `btrfs` CoW check (`CF-01`), `racecheck` (`CF-03`), PPL `<=0.1%` (`CF-17/18`) | Default OFF env flags | SM86 (+ `>=48G`) |
| `PR-3.6` | **Matched `nootxlm` competitive benchmarks** (`Z10B-37`): `FerrousLLM v0.4.1` Linux (`#72`) & `ik_llama.cpp` | `docs/benchmarks/` only | Exact pinned SHAs, safety audit (`Drop`, no hidden downloads), matched GGUF SHA-256 | Docs only | Linux SM86 |
| `PR-3.7` | *(ONLY after maintainer approves `[ABI-APPROVAL-NEEDED #2]`)*: **`zwaand` `isolation_domain` HTTP prefix-cache wiring** (`Z10B-27`) | `include/zwaan_engine.h`, `zwaan_native_abi_*.cpp`, `zwaand/src/inprocess.rs:786-788` | Cross-tenant isolation security tests, private `None` default preserved, `z7_prefix_cache` HTTP live | Config `isolation_domain=None` | CPU + SM86 |

### Phase 4 — IP, Provenance, Supply-Chain & Release Hygiene (`Z10B-41`, `Z10B-42`)

| PR | Scope | Files | Tests & Extra Verification | Rollback | HW Tier |
|---|---|---|---|---|---|
| `PR-4.1` | **CI/Metadata hygiene** (post-maintainer sign-off): `cargo-deny` in PR `ci.yml`, `MANIFEST.in` (`engine/patches/`), `SECURITY.md` version (`0.1.0-beta.5` not `v3.0.0`), PR `#33386` exact upstream SHA, optional `NOTICE` & `SPDX` headers (`0/348`) | `.github/workflows/ci.yml`, `MANIFEST.in`, `SECURITY.md`, `THIRD_PARTY_LICENSES.txt`, optional `NOTICE`, SPDX pass | `cargo deny check licenses advisories`, `sdist` build check, `reuse lint` (if SPDX added) | `git revert` | CI |
| `PR-4.2` | **Release provenance & signing** (maintainer approval + secrets): `actions/attest-build-provenance` on Win ZIP / macOS tarball, CycloneDX/SPDX SBOM, annotated signed tags (`git tag -s`), ruleset `29885886` split, Docker base digest pins, `cudart_static` linkage audit | `.github/workflows/{publish-pypi,release-windows,release-macos}.yml`, `docker/Dockerfile.*`, `tools/github/config/rulesets.json` | Verify Sigstore bundle + SBOM JSON + `ldd`/dumpbin static CUDA check | Revert workflow SHA | CI |

### Phase 5 — External Hardware Gate, Lane B/C Upstream PRs & Stretch-Target Re-evaluation

| Track | Scope (`Z10B` IDs) | Gate / Exit Criteria | Notes |
|---|---|---|---|
| **External HW Gate** | `Z10B-50`: `>=48 GB RAM` Qwen4 `pp=2080` (`#28/#27`), Win11 hybrid `EfficiencyClass` (`#69`), `@Alias4D` Win beta.5 (`#96`), `8–80 GB` `c=8/16/32` (`#42/#45`), SM75/80/89/90/100, Metal/Vulkan/ROCm/MI300X (`#71`), local CUDA `12.8` | Physical runs recorded in provenance JSONL; unrun tiers stay explicitly `NOT_RUN` | No production changes required |
| **Lane B/C Research & Upstream PRs** | `Z10B-43` (`#33` `alignas(64)` + gated notify, `-25%` p50 `[MEASURED]`), `Z10B-44` (PGO/LTO + shared act quant), `Z10B-45` (`#35` `T_C_VKQ=float` + L4/A100), `Z10B-46` (`#36` zero-launch MMQ tail zero), `Z10B-47` (`#69 L6` MSVC `expf`), `Z10B-48` (`#30` blk-tbl FA RFC), `Z10B-49` (`#34` `cudaEventQuery` deadline) | Isolated `scratch/wt-ggml-*` branches ONLY; `ptxas -v` + `initcheck=0` + `<=0.5%` perf delta before filing upstream `ggml-org/llama.cpp` PR | Zero permanent Zwaan GGML patches; adopted on future rebase |
| **Stretch Target (`40 tok/s`)** | `Z10B-36`: Thermal control `<92°C` + `lm_head Q6_K` (`3.24 ms`) study + quantized PLE GPU `ggml_cast` + CPU-DDR batched prefill `B>=512` | Exact Amdahl verification (`24.57 ms/tok` Path A `[MODELED]`); **abandon `500 tok/s` PCIe Gen3 x4 prefill claim** (hard `7.99 ms/tok` wall!) | Explicitly `[ASPIRATIONAL]`, never promise |

---

## 5. Non-Negotiable Guardrails

1. **NO auto-starting Z10-B.** Stop after Wave 3 verification and await explicit user GO.
2. **NO `main` auto-merge, NO force push, NO tag/release cuts, NO PyPI publishes.** Global integrator `z77` requires user approval for every merge.
3. **NO C ABI mutations** (`include/zwaan_engine.h`, `47` frozen `T zwaan_*` symbols) without explicit signed `[ABI-APPROVAL-NEEDED #1/#2/#3]` approval.
4. **NO new GGML patches** on `1579b02` and **NO silent continuation** of `pr33386` ambiguity without maintainer's `Z10B-40` policy decision.
5. **NO duplicating Z7.7/Z8/Z9 work** (`Z77-01..07` are `ALREADY_IN_Z77_PR_READY`; Z8/Z9 own `#26/#27/#31/#32/#37/#44/#51-#55/#59-#61`).
6. **NO re-running rejected ideas** listed in [`11-ranked-optimization-backlog.md §4`](../research/z10a/11-ranked-optimization-backlog.md) (dynamic LRU, default-ON repack/PLE, Gen3 x4 Markov prefetch, `MTP` on 128-exp DDR4 MoE, naive `cudaMemsetAsync`, `RustingStrata License 1.0` copying, implicit lossy LM-head, linear % speedup summation).
