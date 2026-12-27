# Z10-Final Whole-Repository Technical Debt & Consistency Audit

- **Evaluated tree:** `sprint/z10f-inventory` @ `e5c3b3f97e4716f85dccf45314a1054b13dc6be1` (baseline `origin/main` @ `b9894d9c72d5bb536492a3b91015d87205f4bf1c`)
- **Mode:** Read-only audit (`0` source, test, patch, or historical measurement edits)
- **Hard invariants verified at `e5c3b3f`:** `^ZWAAN_API ` count in `include/zwaan_engine.h` = **`47`**; missing symbols in `zwaan/_native_loader.py` = **`0`**; `docs/measurements/**` and `integrations/llama.cpp/argus.patch` untouched.

---

## 1. File-Size Census (`>=1000L` Hard Ceiling & `800–999L` Watchlist)

Exact byte-scan of `git ls-files` (text files only) at `e5c3b3f`:

### 1.1 Code / Header / Script / Test Files `>=1000L` (`2` remaining — down from `6` at `b9894d9c`)

`04ccf3a` and `3830179` resolved `engine/mod.rs`, `zwaan-cli/src/main.rs`, `test_zwaan_z4_hybrid.cpp`, and `test_zwaan_z43_moe_qsa.cpp` below `1000L`. Only two Rust integration test files remain over the hard ceiling:

| Lines | File | Owner / Action |
| ---: | --- | --- |
| `1177` | `rust/crates/zwaan-core/tests/v240_cross_vendor.rs` | `native-exec` (`rust/crates/**`): split by vendor/capability module |
| `1122` | `rust/crates/zwaan-core/tests/z3_scheduler_suite.rs` | `native-exec` (`rust/crates/**`): split by queue/fork/isolation concern |

*(Excluded archival/lock/patch files `>=1000L`: `32` total — `integrations/llama.cpp/argus.patch` `5639L`, `rust/Cargo.lock` `1466L`, and `30` immutable `docs/measurements/**` JSON artifacts. Do NOT modify.)*

### 1.2 Critical Watchlist (`950–999L`, `10` code/test files of `53` in `800–999L`)

| Lines | File | Risk |
| ---: | --- | --- |
| `984` | `rust/crates/zwaan-cli/src/bench_report/serving_ext.rs` | Near ceiling (`16L` margin) |
| `979` | `rust/crates/zwaan-core/src/adaptive_control/controller.rs` | Near ceiling (`21L` margin) |
| `976` | `rust/crates/zwaan-core/src/scheduler/policy.rs` | Near ceiling |
| `976` | `rust/crates/zwaan-core/src/distributed/placement.rs` | Near ceiling (Z9) |
| `971` | `rust/crates/zwaan-core/tests/z7_scheduler_adaptive.rs` | Test file near ceiling |
| `966` | `rust/crates/zwaan-core/tests/z9_distributed_foundations.rs` | Test file near ceiling (Z9) |
| `958` | `tools/validation/z9_external_hw_kit.py` | Validation script near ceiling |
| `954` | `rust/crates/zwaan-core/src/planner/mod.rs` | Near ceiling |
| `952` | `rust/crates/zwaand/src/inprocess.rs` | Near ceiling |
| `950` | `rust/crates/zwaand/tests/z7_serving_integration.rs` | Test file near ceiling |

*Remaining `43` files in `800–949L` (notably `zwaan_admission.h` `916L`, `zwaan_qwen2_graph.cpp` `914L`, `test_zwaan_z72_paged_kv.cpp` `913L`, `adaptive_cost.rs` `906L`, `sanitize.rs` `906L`, `zwaan_qwen2_eval.cpp` `906L`, `zwaan_kv_cache.cpp` `905L`, `test_zwaan_expert_cache.cpp` `903L`, `zwaan_moe_split_prefill.cpp` `902L`, `zwaan_moe_split_hybrid.cpp` `900L`, `zwaan_platform.h` `898L`, legacy `ggml_layer_prefill.cpp` `898L`, `gguf.rs` `888L`, `zwaan_qwen2_create.cpp` `887L`, `openai.rs` `880L`, `safety_floor.rs` `878L`, `inprocess_plan.rs` `868L`, `z8_eval_metrics.cpp` `858L`, `zwaan_moe_streamer.cpp` `858L`). Plus `3` archival `docs/measurements/v080-libargus-2026-10-27/*.cpp` (`803–866L`). Note `arch-dense` MUST split new descriptors into `zwaan_arch_catalog_*.cpp` so `zwaan_arch_desc.cpp` stays well under `800L`, and `zwaan_qwen2_graph.cpp` (`914L`) has only `86L` margin before `1000L`!*

---

## 2. `"zero GGML patches"` Inconsistency & `pr33386` Patch Register (`D-04`)

`engine/patches/ggml-cpu-q40-repack-pr33386.patch` (`SHA-256 9b1f8482...`) remains **`INTERIM_RETAINED`** with **`9` active apply sites across `6` workflows** + `scripts/build_backend.sh:162` + `MANIFEST.in:15`:
- `.github/workflows/ci.yml`: L235, L411
- `.github/workflows/macos-ci.yml`: L173, L584
- `.github/workflows/publish-pypi.yml`: L114
- `.github/workflows/release-macos.yml`: L174
- `.github/workflows/release-windows.yml`: L112, L281
- `.github/workflows/windows-ci.yml`: L99

Note `ec940cf` wired Zwaan-owned `ZwaanBlockQ4_0x8` into the native graph (`zwaan_arch_ops.cpp`, `zwaan_moe_split_*.cpp`, `zwaan_weight_loader.cpp`, `zwaan_repack_loader.cpp`), **but** real-model Colab C3 / `D-11` Exp C and `Q4_K`/`Q2_K` ports remain pending — do NOT claim `"zero GGML patches"` globally until `D-04` clears.

### 2.1 Remaining Unqualified / Misleading `"zero GGML patches"` Docs

| Location | Issue | Owner / Disposition |
| --- | --- | --- |
| `docs/development/z6-sprint-summary.md:27` | States `zero GGML patches` unqualified (accurate for local `ggml-base`, false for CI release CPU wheels) | `docs-community` / maintainer: qualify wording |
| `docs/development/z7-sprint-summary.md:36` | Same unqualified `zero GGML patches` | `docs-community` / maintainer: qualify wording |
| `docs/plans/z7-architecture-contracts.md:5,357,379` | Three unqualified `zero GGML patches` assertions | `docs-community` / maintainer: qualify wording |
| `docs/plans/z9-final-handoff.md:152` | Unqualified `zero GGML patches` | `docs-community` / maintainer: qualify wording |
| `docs/roadmap/post-alpha-backlog.md:16` | Historical Z7 row says `zero GGML patches` (while L61 accurately tracks `pr33386`) | `docs-community`: add parenthetical qualifier |
| `docs/releases/v0.1.0-beta.5.md:10` | Frozen release note (`Zero-Patch Persistent CPU Thread Pool` refers to threadpool specifically) | **KEEP** (frozen historical note; accurate for Z6.7 threadpool) |
| `docs/measurements/z6-final-report/REPORT.md`, `z7-final-report/REPORT.md` | Historical measurement reports | **DO NOT MUTATE** (`AGENTS.md §4`) |
| `docs/research/z10a/*` | Accepted historical corpus (`00`/`10`/`README` already disclose `pr33386`; `04`/`04a`/`11` say zero-patch invariant) | **DO NOT MUTATE** historical corpus |
| `engine/include_internal/{zwaan_cpu_threadpool,zwaan_format_layer,zwaan_native_q40}.h`, `engine/src/{zwaan_gguf_digest,zwaan_kernel_dispatch,zwaan_native_q40*}.cpp`, `tools/validation/colab_z10b_worker.py:182` | Accurate for those specific Zwaan-owned modules / unpatched Colab `ggml-base` substrate | **KEEP** (module-scoped, factually accurate) |

*Already clean:* `README.md:21`, `README_TR.md:21`, `docs/architecture/{compatibility-expansion-policy,z8-capability-matrix,z8-format-quant-contract,z9-execution-and-distributed}.md`, `docs/guides/{architecture-and-adaptive-control,matrices-and-limitations}.md`.

---

## 3. Legacy `ARGUS` Leftovers Inventory (`#43` / `Z10B-38`)

Excluding `docs/measurements/**`, `integrations/llama.cpp/argus.patch`, `docs/research/**`, `docs/releases/**`, and `CHANGELOG.md`: **`3,088` case-insensitive hits across `198` files**, including **`155` `ARGUS_*` lines** inside `rust/`, `engine/`, `zwaan/`, `scripts/`, and `tools/`.

| Category | Key Files / Lines | Count / Risk | Disposition |
| --- | --- | --- | --- |
| **1. G5-gated retirement surface** (`#43`) | `include/argus_engine.h` (`222`), `engine/src/argus_abi_compat.cpp` (`142`), `argus_cache/csrc/**` (`24` files), `engine/src/llama_ref_*.{h,cpp}` (`40`), `tests/test_native_libargus.py` (`73`), `tests/cpp/test_{argus_*,ggml_decode_attention,ggml_split_attention,llama_kv_tiers}.cpp`, `tools/diff_diag/argus_*.cpp`, `ci.yml` (`llama-cpp-patch-build`, `vulkan-compile`), `nightly.yml` (`rocm-compile-only`) | Largest bulk | `APPROVAL_BLOCKED` (`#43`; excluded from wheel/native targets) |
| **2. Active CLI / tuner / script `ARGUS_*` debt** | `rust/crates/zwaan-core/src/command/mod.rs:544,644,736,743,747` (`ARGUS_VOC_DIR`, `ARGUS_RS_GPU_OPT`, `ARGUS_ADAPTIVE_MTP`, `ARGUS_DECODE_PROFILE`), `rust/crates/zwaan-cli/src/tuner/{mod.rs:228,candidates.rs:262}` (`ARGUS_RS_GPU_OPT`), `cli.rs:58,147`, `profile.rs:232`, `scripts/build_backend.sh:168` (`[argus]` log prefix), `scripts/rocm_headless_bench.sh` (`18` hits) | User-visible legacy env/output | **Safe Phase A cleanup** (`native-exec`/`consolidator`): add canonical `ZWAAN_*` names + deprecation warnings |
| **3. Stale docs / config metadata** | `rust/crates/zwaan-core/src/engine/types.rs:7` (comment claims `Native` loads `libargus_native_engine.so`!), `tools/github/config/repository.json:3` (`"current_name": "argus"`), `docs/architecture.md` (`20`), `docs/plans/roadmap-v2.3-v2.5.md` (`20`), `docs/development/z5.1-native-only-audit.md` (`46`), `docs/launch/PUBLIC_LAUNCH_DRAFTS.md` (`4`) | Misleading comments/config | `native-exec` (`types.rs:7`), `consolidator` (`repository.json`), `docs-community` (stale docs) |
| **4. Intentional compatibility aliases** | `rust/crates/zwaan-core/src/config/mod.rs` (`~/.argus_runtime` fallback), `p3_profiles.rs:5`, `openai_validate.rs` (`argus_routing`), `chat_proxy.rs:556` (`argus_voc`), `engine/ffi.rs` (`allow_legacy`, Reference only), `tools/validation/run.py:557` | Back-compat | **KEEP** until `#43` deprecation cycle / major v2 |
| **5. On-disk binary format magic** | `"ARGETRC\0"` in `zwaan_routing_trace.h:137`, `zwaan_expert_cache_lfu.cpp:46`, `replay_trace.rs:13` | Breaks existing calibration traces if renamed | **KEEP** (support dual-read if a v2 magic is ever introduced) |
| **6. Permanent negative hygiene guards** | `ci.yml:112,130,466`, `macos-ci.yml:232`, `publish-pypi.yml:175`, `test_import_hygiene.py`, `build_{native_wheel,macos_tarball,windows_zip}.py`, `cuda_substrate_cache.py`, `colab_substrate.py`, `colab_z10b_worker.py` | Prevents regressions | **KEEP PERMANENTLY** |

---

## 4. Incomplete Implementations, Fail-Closed Stubs & Outdated Assumptions

| Location | Finding | Owner / Action |
| --- | --- | --- |
| `engine/src/zwaan_arch_desc.cpp:284,290,327,337,341,358,524` | Outdated error strings citing `"in Z8.1"` and `"in Z4.1b"` | `arch-dense`: update to version-neutral messages while editing arch catalog |
| `engine/src/zwaan_qwen2_runner.cpp:265` | Passes hardcoded `/*flash_attn=*/true` into `resolve_mixed_kv_dtypes` (`Z10B-09`), contradicting `zwaan_qwen2_create.cpp:134,151` & `zwaan_paged_kv_caps.cpp:81` | `native-exec`: pass actual `flash_attn` flag + regression test (`#52`) |
| `engine/src/zwaan_native_abi_lifecycle.cpp:348,530` | `n_tensor_overrides > 0` and `adaptive_mtp` remain fail-closed (`Z10B-30`) | `native-exec` / `#96`, `#44` |
| `engine/include_internal/zwaan_moe_streaming.h:77` | Explicit fail-closed stub comment (`throughout Z4.2`) | `native-exec`: verify reachability or remove dead comment/stub |
| `rust/crates/zwaand/src/api_ops.rs:163` | Profile/expert counter reset `"not implemented for in-process mode yet"` | `native-exec`: implement or document explicit limitation (`#45`) |
| `rust/crates/zwaand/src/inprocess_plan.rs:250` | Fail-closed guard for unimplemented in-process features (`draft_model`/`adaptive_mtp`) | **KEEP** (honest fail-closed contract) |
| `rust/crates/zwaan-core/src/hw_discovery/mod.rs:712` | `desktop_session` checks only `WAYLAND_DISPLAY`/`DISPLAY` -> always `false` on Windows (`#69`) | `native-exec`: add Windows session detection |
| `rust/crates/zwaan-core/src/config/mod.rs:56` | `DEFAULT_KV_CACHE_TYPE = "q4_0"` retained for legacy schema-v3 compat (coerced to `f16` on native) | `maintainer-gate` (`#68` schema-v3 retirement) |
| `tools/validation/compatibility_discovery.py:24-37,96-100` | `#60` gap: only scans `llama.cpp/src/models` & `ggml.h`; misses SafeTensors, Basalt, tokenizers, chat templates, hardware backends, `compatibility-registry.json`, and `#28/#29/#30/#55` dedup refs | `consolidator` + `arch-inventory` |
| `docs/guides/*.md`, `docs/plans/z10b-release-readiness.md`, `docs/research/z10b/b0-integrated-reaudit.md` | Baseline references cite `61c1824` / `b9894d9c` instead of `e5c3b3f` (`ec940cf`–`e5c3b3f` deltas not reflected) | `docs-community`: refresh after Z10-Final integration |

---

## 5. Duplicated Code, Redundant Wrappers & Consolidation Debt

| Area | Exact Duplication Sites | Recommended Fix (`Ponytail`) |
| --- | --- | --- |
| **Overflow / alignment math** (`Z10B-28`) | `zwaan_checked_math.h` exists, **yet** local duplicates remain in `zwaan_expert_cache.cpp:31` (`checked_align_up_u64`), `zwaan_gguf_shards.cpp:44` (`checked_add_u64`), `zwaan_kv_cache.cpp:19` (`align_up`), `zwaan_memory_estimate.cpp:15` (`sat_add_u64`), `zwaan_moe_split_exec.cpp:29` (`align_up_sz`) | `native-exec`: reuse `zwaan_checked_math.h` |
| **FNV-1a hashing** (`Z10B-28`) | C++: `zwaan_arch_hybrid_desc.cpp:102`, `zwaan_paged_kv_alloc.cpp:94`, `zwaan_paged_kv_seq.cpp:27`, `zwaan_recurrent_state.cpp:27`. Rust: `hw_discovery/mod.rs:688` canonical, plus `bench_report/native.rs:88`, `examples/g1_fourway_rust.rs:34`, `examples/z3_bench.rs:127`, `prefix_cache/trie.rs:21` | `native-exec`: consolidate C++ helper & Rust `bench_report/native.rs` |
| **Post-init VRAM clamp** (`Z10B-28`) | `rust/crates/zwaan-cli/src/bench_report/native.rs:301` **and** `rust/crates/zwaand/src/inprocess_plan.rs:278` both define `clamp_post_init_gpu_free_vram` (separate from C++ `zwaan_checked_math.h:56`) | `native-exec`: hoist single helper into `zwaan-core` |
| **Passthrough wrapper** | `engine/src/zwaan_residency.cpp:49` `host_page_size()` (1-line wrapper called at L56/104/152/348) | Minor; inline during next `zwaan_residency.cpp` edit |
| **Overlapping planners** | `rust/crates/zwaan-core/src/vram_planner.rs` still used by `inspect_plan.rs`, `command/mod.rs`, `planner/native_plan.rs`, `golden_fixtures.rs` alongside `planner/` | `native-exec`: keep pub API, delegate internals to `planner/` |
| **Stale `zwaan_qwen2_eval.cpp` hot alloc** | `zero_sids` vector at `engine/src/zwaan_qwen2_eval.cpp:118` | Minor; reuse scratch buffer if touched |

---

## 6. Supply-Chain, Packaging, CI & Governance Debt

- **`.reuse/LICENSES/` vs root `LICENSES/`** (`consolidator` / `maintainer-gate`): upstream `reuse lint` expects root `LICENSES/`, while B.5 placed texts under `.reuse/LICENSES/`. (`verify_provenance.py` accepts both.)
- **Docker CUDA version mismatch**: `docker/Dockerfile.cuda` pins `nvidia/cuda:12.6.3-*` while release CI builds CUDA `12.8.0` (`#50`).
- **Unsigned tags & attestations** (`maintainer-gate`): `0/32` existing tags signed; `actions/attest-build-provenance` not yet wired into `release-windows.yml` / `release-macos.yml`; live ruleset `29885886` split pending.
- **Stale un-disposed scratch references in docs**: `docs/research/z10b/b0-integrated-reaudit.md` references `scratch/global-coordination/handoffs/z77-to-*.json` and `scratch/z10b-results/b0/reconciliation_58.json` (outside git); canonical committed source is now [`z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json).
- **Zero-dependency Python hygiene**: `pyproject.toml` stays `dependencies = []`; `zwaan/_native_loader.py` binds all `47/47` C ABI symbols cleanly (`0` missing).
- **Local tools absent / unrun**: `cargo-deny`, `reuse`, `syft`, `cosign`, `ruff` (covered by CI runners where configured), plus heavy local CPU/GPU benchmarks suspended pending cooling maintenance.
- **Unverified obsolete/stale docs needing review (`docs-community`)**: `docs/development/z5.1-native-only-audit.md`, `docs/development/z5-checkpoint-2026-12-22.md`, `docs/launch/PUBLIC_LAUNCH_DRAFTS.md` (superseded by `docs/visibility-drafts/*`), `docs/plans/roadmap-v2.3-v2.5.md`, `docs/plans/z5.2-execution-plan.md`, `docs/plans/z8-morning-handoff.md`. Do NOT delete historical records without maintainer approval — add archival banners or cross-links instead.

---

## 7. Prioritized Debt Remediation Map

| Priority | Action | Owner |
| --- | --- | --- |
| **P0** | Fix `zwaan_qwen2_runner.cpp:265` (`Z10B-09`, `#52`), verify `D-04` native `Q4_0x8` on Colab C3 (`#29`/`#38`), audit `zwaan_mgpu_*`/`zwaand`/scheduler (`#30`/`#45`) | `native-exec` / `colab-val` |
| **P1** | Split `v240_cross_vendor.rs` (`1177L`) and `z3_scheduler_suite.rs` (`1122L`) below `1000L`; watch `zwaan_qwen2_graph.cpp` (`914L`), `serving_ext.rs` (`984L`), `controller.rs` (`979L`) | `native-exec` / `arch-dense` |
| **P1** | Fix `hw_discovery/mod.rs:712` Windows `desktop_session` (`#69`), extend `compatibility_discovery.py` (`#60`), review `pr_policy_check.py` Risk 2 (`#18`) | `native-exec` / `consolidator` |
| **P2** | Dedup `zwaan_checked_math.h` callers, `fnv1a_*`, and `clamp_post_init_gpu_free_vram` (`Z10B-28`); Phase A `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT` deprecation; fix `engine/types.rs:7`, `repository.json:3`, `zwaan_arch_desc.cpp` `"in Z4.1b"`/`"in Z8.1"` | `native-exec` / `consolidator` / `arch-dense` |
| **P2** | Qualify remaining unqualified `"zero GGML patches"` docs (§2.1), banner superseded launch/sprint drafts, refresh `docs/guides/*` baselines post-integration | `docs-community` |
| **P3** | Stage `#41` PEP 503 index, `#49` CUDA cold-rebuild sharding, `#50` GHCR CUDA 12.8 Dockerfile; leave G5 (`#43`), schema-v3 (`#68`), root `LICENSES/`, attestations, tag signing, and `#31/#35/#36` for maintainer approval | `consolidator` / `maintainer-gate` |
