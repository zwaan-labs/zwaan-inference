# Z10-Final Whole-Repository Technical Debt & Consistency Audit

- **Evaluated tree:** `sprint/z10f-inventory` synced to `sprint/z10f-integrated` @ `600500b` (prior baseline `e5c3b3f97e4716f85dccf45314a1054b13dc6be1`; `origin/main` `b9894d9c72d5bb536492a3b91015d87205f4bf1c`)
- **Mode:** Read-only audit (`0` source, test, patch, or historical measurement edits)
- **Hard invariants verified at `600500b`:** `^ZWAAN_API ` count = **`47`**; missing symbols in `zwaan/_native_loader.py` = **`0`**; **`0` code/test files `>=1000L`** (`v240_cross_vendor.rs` and `z3_scheduler_suite.rs` split in `0e3a4e3`); `docs/measurements/**` and `integrations/llama.cpp/argus.patch` untouched.

> **Wave 2 Status Summary (`600500b`):** Closed since `e5c3b3f` — **`0` files `>=1000L`** (`0e3a4e3`); `zwaan/native.py` `import os` + `PagedKvParams` re-export, root `LICENSES/`, Docker non-root/loopback `127.0.0.1:8090`, `.dockerignore`, SSH `%q`, `hardware-manual.yml`, and `tools/github/config/repository.json` (`9e5c69e..90dd94a`); `compatibility-registry.json` fail-loud discovery (`8b06ab8..f099e33`); `Z10B-09` (`zwaan_qwen2_runner.cpp:259`), `#14` SSE `content+text`, `engine/types.rs:7`, `MoEStreamer`/D-04/D-11/PagedKV/BufferPool/MgpuTransfer/scheduler (`0e3a4e3`); `zwaan_arch_desc.cpp` stale `Z4.1b`/`Z8.1` strings (`a1f804a`); 11 hybrid/SSM/RWKV E2E (`e1e6e70`/`51b5126`); 6 unqualified `"zero GGML patches"` docs (`3c76b81`); `hw_discovery/mod.rs:702-709` Windows `SESSIONNAME` verified already present. Remaining: `pr33386` `INTERIM_RETAINED` (`Q4_K`, C5 `d04_vs_base` tok-1 diff), `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT`, `Z10B-28` math/`fnv1a`/`clamp_post_init_gpu_free_vram` dedup, `MXFP4`/`NVFP4`/`kimi-k2` pretok, `#43`/`#68`/`#31`/`#35`/`#36`/`#50`, and post-maintenance local RTX 3050 Ti validation.

---

## 1. File-Size Census (`>=1000L` Hard Ceiling & `800–999L` Watchlist)

Exact byte-scan of `git ls-files` (text files only) at `600500b`:

### 1.1 Code / Header / Script / Test Files `>=1000L` (**`0` remaining** — down from `2` at `e5c3b3f` and `6` at `b9894d9c`)

`0e3a4e3` (`native-exec`) split both remaining Rust test files cleanly below `1000L`: `v240_cross_vendor.rs` (`1177L`) -> `v240_cross_vendor/{fixture,main,preflight}.rs` (`302/474/421L`), and `z3_scheduler_suite.rs` (`1122L`) -> `z3_scheduler_suite/{main,mock}.rs` (`758/408L`).

*(Excluded archival/lock/patch files `>=1000L`: `32` total — `integrations/llama.cpp/argus.patch` `5639L`, `rust/Cargo.lock` `1466L`, and `30` immutable `docs/measurements/**` JSON artifacts. Do NOT modify.)*

### 1.2 Critical Watchlist (`950–999L`, `11` code/test files; `48` in `800–949L`)

- `984` `serving_ext.rs` · `979` `controller.rs` · `976` `policy.rs` · `976` `placement.rs` · `971` `z7_scheduler_adaptive.rs` · `966` `z9_distributed_foundations.rs` · `961` `tools/validation/colab_z10b_worker.py` · `958` `z9_external_hw_kit.py` · `954` `planner/mod.rs` · `952` `inprocess.rs` · `950` `z7_serving_integration.rs`.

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

### 2.1 `"zero GGML patches"` Docs Reconciliation Status (`3c76b81`)

- **Fixed in `3c76b81` (`docs-community`):** `docs/development/z6-sprint-summary.md:27`, `docs/development/z7-sprint-summary.md:36`, `docs/plans/z7-architecture-contracts.md:5,357,379`, `docs/plans/z9-final-handoff.md:152`, and `docs/roadmap/post-alpha-backlog.md:16`.
- **Preserved / untouched:** `docs/releases/v0.1.0-beta.5.md:10` (frozen release note), `docs/measurements/**` (immutable), `docs/research/z10a/*` (historical corpus), and module-scoped comments in `engine/` & `tools/validation/colab_z10b_worker.py:182`.

*Already clean:* `README.md:21`, `README_TR.md:21`, `docs/architecture/{compatibility-expansion-policy,z8-capability-matrix,z8-format-quant-contract,z9-execution-and-distributed}.md`, `docs/guides/{architecture-and-adaptive-control,matrices-and-limitations}.md`.

---

## 3. Legacy `ARGUS` Leftovers Inventory (`#43` / `Z10B-38`)

Excluding `docs/measurements/**`, `integrations/llama.cpp/argus.patch`, `docs/research/**`, `docs/releases/**`, and `CHANGELOG.md`: **`3,088` case-insensitive hits across `198` files**, including **`155` `ARGUS_*` lines** inside `rust/`, `engine/`, `zwaan/`, `scripts/`, and `tools/`.

| Category | Key Files / Lines | Count / Risk | Disposition |
| --- | --- | --- | --- |
| **1. G5-gated retirement surface** (`#43`) | `include/argus_engine.h` (`222`), `engine/src/argus_abi_compat.cpp` (`142`), `argus_cache/csrc/**` (`24` files), `engine/src/llama_ref_*.{h,cpp}` (`40`), `tests/test_native_libargus.py` (`73`), `tests/cpp/test_{argus_*,ggml_decode_attention,ggml_split_attention,llama_kv_tiers}.cpp`, `tools/diff_diag/argus_*.cpp`, `ci.yml` (`llama-cpp-patch-build`, `vulkan-compile`), `nightly.yml` (`rocm-compile-only`) | Largest bulk | `APPROVAL_BLOCKED` (`#43`; excluded from wheel/native targets) |
| **2. Active CLI / tuner / script `ARGUS_*` debt** | `rust/crates/zwaan-core/src/command/mod.rs:544,644,736,743,747` (`ARGUS_VOC_DIR`, `ARGUS_RS_GPU_OPT`, `ARGUS_ADAPTIVE_MTP`, `ARGUS_DECODE_PROFILE`), `rust/crates/zwaan-cli/src/tuner/{mod.rs:228,candidates.rs:262}` (`ARGUS_RS_GPU_OPT`), `cli.rs:58,147`, `profile.rs:232`, `scripts/build_backend.sh:168` (`[argus]` log prefix), `scripts/rocm_headless_bench.sh` (`18` hits) | User-visible legacy env/output | **Safe Phase A cleanup** (`native-exec`/`consolidator`): add canonical `ZWAAN_*` names + deprecation warnings |
| **3. Stale docs / config metadata** | `rust/crates/zwaan-core/src/engine/types.rs:7` (**FIXED** in `0e3a4e3`), `tools/github/config/repository.json:3` (**FIXED** in `9e5c69e`); remaining docs: `docs/architecture.md`, `docs/plans/roadmap-v2.3-v2.5.md`, `docs/development/z5.1-native-only-audit.md`, `docs/launch/PUBLIC_LAUNCH_DRAFTS.md` | `docs-community` archival banners (`a243202`) | Done for code/config |
| **4. Intentional compatibility aliases** | `rust/crates/zwaan-core/src/config/mod.rs` (`~/.argus_runtime` fallback), `p3_profiles.rs:5`, `openai_validate.rs` (`argus_routing`), `chat_proxy.rs:556` (`argus_voc`), `engine/ffi.rs` (`allow_legacy`, Reference only), `tools/validation/run.py:557` | Back-compat | **KEEP** until `#43` deprecation cycle / major v2 |
| **5. On-disk binary format magic** | `"ARGETRC\0"` in `zwaan_routing_trace.h:137`, `zwaan_expert_cache_lfu.cpp:46`, `replay_trace.rs:13` | Breaks existing calibration traces if renamed | **KEEP** (support dual-read if a v2 magic is ever introduced) |
| **6. Permanent negative hygiene guards** | `ci.yml:112,130,466`, `macos-ci.yml:232`, `publish-pypi.yml:175`, `test_import_hygiene.py`, `build_{native_wheel,macos_tarball,windows_zip}.py`, `cuda_substrate_cache.py`, `colab_substrate.py`, `colab_z10b_worker.py` | Prevents regressions | **KEEP PERMANENTLY** |

---

## 4. Incomplete Implementations, Fail-Closed Stubs & Outdated Assumptions

| Location | Finding | Owner / Action |
| --- | --- | --- |
| `engine/src/zwaan_arch_desc.cpp` stale `"in Z8.1"` / `"in Z4.1b"` strings | **FIXED** in `a1f804a` (`0` hits at `600500b`) | `CLOSED` |
| `engine/src/zwaan_qwen2_runner.cpp:259` (`Z10B-09`) | **FIXED** in `0e3a4e3` (`req_fa_probe = (attn_dispatch != Standard)`) | `CLOSED` (`#52`) |
| `engine/src/zwaan_native_abi_lifecycle.cpp:348,530` | `n_tensor_overrides > 0` and `adaptive_mtp` remain fail-closed (`Z10B-30`) | `OPEN` (`#96`, `#44`) |
| `engine/include_internal/zwaan_moe_streaming.h:77` | Explicit fail-closed stub comment (`throughout Z4.2`) | `OPEN` (cleanup check) |
| `rust/crates/zwaand/src/api_ops.rs:159-163` | Returns `501` (no counter-reset export in frozen 47-symbol C ABI) | `DEFERRED` (honest fail-closed) |
| `rust/crates/zwaand/src/inprocess_plan.rs:250` | Fail-closed guard for unimplemented in-process features (`draft_model`/`adaptive_mtp`) | **KEEP** (honest fail-closed contract) |
| `rust/crates/zwaan-core/src/hw_discovery/mod.rs:702-714` | Windows `SESSIONNAME` detection **already present** (`#[cfg(target_os = "windows")]`) | `CLOSED` (`#69` note corrected) |
| `rust/crates/zwaan-core/src/config/mod.rs:56` | `DEFAULT_KV_CACHE_TYPE = "q4_0"` retained for legacy schema-v3 compat (coerced to `f16` on native) | `maintainer-gate` (`#68` schema-v3 retirement) |
| `tools/validation/compatibility_discovery.py` | **UPDATED** (`8b06ab8..f099e33`): loads canonical `compatibility-registry.json` fail-loud with shared `gguf_arch` status aggregation; SafeTensors/Basalt/tokenizer/backend scanning still open | `PARTIAL` (`#60`) |
| `docs/guides/*.md`, `docs/plans/z10b-release-readiness.md`, `docs/research/z10b/b0-integrated-reaudit.md` | `3c76b81`/`a243202` updated user docs; final registry/Colab sync pending post-integration | `docs-community` final pass |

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

- **Root `LICENSES/`** (`9e5c69e`): verbatim `LICENSES/{Apache-2.0,MIT}.txt` added alongside `.reuse/LICENSES/` for upstream `reuse lint` compatibility (`verify_provenance.py` 7/7 PASS).
- **Docker hardening** (`90dd94a`): non-root `USER zwaan`, loopback default `127.0.0.1:8090`, `.dockerignore` expanded; `docker/Dockerfile.cuda` still targets CUDA `12.6.3` while release CI builds `12.8.0` (`#50`).
- **Additional F8/F9 findings (`consolidator`):** `102/114` Rust `unsafe {` blocks lack `// SAFETY:` comments; `windows-ci.yml` (`windows-cuda-dryrun`, `linux-cpu-golden`) omits `pr33386` whereas `release-windows.yml`/`macos-ci.yml` apply it; `hardware-manual.yml` dead input fixed in `90dd94a`.
- **Unsigned tags & attestations** (`maintainer-gate`): `0/32` existing tags signed; `actions/attest-build-provenance` not yet wired into `release-windows.yml` / `release-macos.yml`; live ruleset `29885886` split pending.
- **Stale un-disposed scratch references in docs**: `docs/research/z10b/b0-integrated-reaudit.md` references `scratch/global-coordination/handoffs/z77-to-*.json` and `scratch/z10b-results/b0/reconciliation_58.json` (outside git); canonical committed source is now [`z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json).
- **Zero-dependency Python hygiene**: `pyproject.toml` stays `dependencies = []`; `zwaan/_native_loader.py` binds all `47/47` C ABI symbols cleanly (`0` missing).
- **Local tools absent / unrun**: `cargo-deny`, `reuse`, `syft`, `cosign`, `ruff` (covered by CI runners where configured), plus heavy local CPU/GPU benchmarks suspended pending cooling maintenance.
- **Unverified obsolete/stale docs needing review (`docs-community`)**: `docs/development/z5.1-native-only-audit.md`, `docs/development/z5-checkpoint-2026-12-22.md`, `docs/launch/PUBLIC_LAUNCH_DRAFTS.md` (superseded by `docs/visibility-drafts/*`), `docs/plans/roadmap-v2.3-v2.5.md`, `docs/plans/z5.2-execution-plan.md`, `docs/plans/z8-morning-handoff.md`. Do NOT delete historical records without maintainer approval — add archival banners or cross-links instead.

---

## 7. Prioritized Debt Remediation Map

| Priority | Action | Status / Owner |
| --- | --- | --- |
| **P0** | `Z10B-09` (`runner.cpp:259`), `D-04` `Q4_0x8` hardening + SM75 C3, `zwaan_mgpu_*`/`zwaand`/scheduler audit | **Landed** (`0e3a4e3`, `600500b`); local RTX 3050 Ti Exp C & `Q4_K` D-04 remain (`native-exec` / maintainer) |
| **P1** | Split `v240_cross_vendor.rs` & `z3_scheduler_suite.rs` below `1000L` | **CLOSED** (`0e3a4e3`, `0` files `>=1000L`); monitor `11` files at `950–999L` |
| **P1** | `hw_discovery/mod.rs` Windows `SESSIONNAME`, `compatibility_discovery.py` registry integration, root `LICENSES/`, `native.py` `import os`, Docker hardening | **Landed** (`9e5c69e..90dd94a`, `f099e33`); `pr_policy_check.py` Risk 2 & SafeTensors/tokenizer discovery open (`consolidator`) |
| **P2** | `engine/types.rs:7`, `repository.json:3`, `zwaan_arch_desc.cpp` stale strings | **CLOSED** (`0e3a4e3`, `9e5c69e`, `a1f804a`) |
| **P2** | Dedup `zwaan_checked_math.h`, `fnv1a_*`, `clamp_post_init_gpu_free_vram` (`Z10B-28`); Phase A `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT` deprecation; Rust `// SAFETY:` comments | Open (`native-exec` / `consolidator`) |
| **P2** | Qualify `"zero GGML patches"` docs (§2.1), banner superseded drafts | **Landed** (`3c76b81`, `a243202`); final baseline/table sync in `docs-community` Wave 2 |
| **P3** | Stage `#41`/`#49`/`#50`; leave G5 (`#43`), schema-v3 (`#68`), attestations, tag signing, ruleset split, and `#31/#35/#36` for maintainer approval | Open (`consolidator` / `maintainer-gate`) |
