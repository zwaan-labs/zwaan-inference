# Z10-Final F5 Repository Consolidation Report

- **Branch / Worktree:** `sprint/z10f-consolidate` (`scratch/wt-zwaan-z10f-consolidate`)
- **Base Commit:** `e5c3b3f97e4716f85dccf45314a1054b13dc6be1`
- **Scope:** Whole-repo dead code, obsolete scripts, duplicate files, legacy `ARGUS` leftovers, environment/default consistency, line-count gate compliance, and remote branch/label/milestone/settings cleanup recommendations.
- **Hard Guardrails Honored:** Zero remote GitHub mutations; zero version bumps (`pyproject.toml`, `rust/Cargo.toml` untouched); zero deletions in `docs/measurements/**`; `integrations/llama.cpp/argus.patch` preserved unmodified; zero edits outside exclusively owned paths.

---

## 1. Cleanups & Fixes Applied on `sprint/z10f-consolidate`

| File | Category | Change | Verification |
|---|---|---|---|
| `zwaan/native.py`, `zwaan/__init__.py` | Runtime bug fix + export parity | Added missing `import os` (fixes `NameError` in `NativeEngine.load_model()` at L240 `os.fsencode(...)` and `NativeModel.create_context(n_threads=None)` at L415 `os.cpu_count()`). Re-exported `PagedKvParams` from `zwaan/__init__.py` matching `zwaan/native.py:81` (#14/#15/#23). | Regression test in `tests/test_import_hygiene.py`; `pytest` PASS. |
| `tools/github/config/repository.json` | Legacy config fix | Updated `"current_name"` from `"argus"` to `"zwaan-inference"` so `apply_settings.py`, `audit.py`, and `sync_labels.py` default to `zwaan-labs/zwaan-inference` (`migrate_repository.py:33-36` stays idempotent). | `git grep` callers verified; dry-run safe. |
| `scripts/build_backend.sh` | Redundant fallback cleanup | Collapsed duplicated `${VAR:-${VAR:-default}}` expressions on `ZWAAN_BUILD_PROFILE`, `ZWAAN_LLAMA_CPP_DIR`, and `ZWAAN_BUILD_JOBS` (artifact of prior rename). | `bash -n scripts/*.sh` PASS. |
| `scripts/setup_headless.sh` | Stale `ARGUS` comments | Updated comments at lines 47 and 51 (`argus + argusd` → `zwaan + zwaand`, `libargus` → `reference adapter`). Preserved `ARGUS_*` env fallbacks for compatibility. | `bash -n scripts/*.sh` PASS. |
| `scripts/rocm_headless_bench.sh` | Logic bug + fail-closed health check | Fixed `g6_r3_argus_auto` arm passing `{"ARGUS_AUTO": "0"}` instead of `"1"` (line 206). Added explicit `RuntimeError` if the 300-iteration `/health` loop expires without reaching `200`. | `bash -n scripts/*.sh` PASS; physical ROCm runtime `NOT_TESTED`. |
| `.github/workflows/ci.yml` | CI hygiene hardening | Expanded `bash -n` shell syntax check from 3 scripts to `scripts/*.sh` (all 7 scripts). | `bash -n scripts/*.sh` PASS; `tests/test_ci_workflows.py` PASS. |
| `.github/workflows/nightly.yml` | Supply-chain pin | Pinned `rocm/dev-ubuntu-24.04:6.3.3-complete` to verified digest `@sha256:7fd3bf472eb53e1c45301e727641086a5273020ed8ce748edb6bbb1fad7d2bd6` (matching `docker/Dockerfile.rocm:4`). | Regression test added in `tests/test_ci_workflows.py`. |
| `LICENSES/{Apache-2.0,MIT}.txt`, `REUSE.toml`, `MANIFEST.in`, `tools/packaging/verify_provenance.py` | REUSE v3.3 compliance | Added verbatim standard SPDX license texts in root `LICENSES/` (while preserving `.reuse/LICENSES/` for compatibility), updated `REUSE.toml`, `MANIFEST.in`, and `verify_provenance.py`. Zero license term changes. | `verify_provenance.py` + `--self-test` + `sdist` listing PASS. |
| `tools/packaging/build_native_wheel.py` | Packaging security gate | Extended forbidden staged library filename check to reject `libnvrtc*`, `libcudnn*`, `libcuda.so`, and `libcuda.so.*` alongside `libcudart*`/`libcublas*`/`libnvidia*`. | Wheel build & ELF audit (see F9 report). |
| `tools/packaging/generate_sbom.py` | SBOM determinism | Included SHA-256 digest of all locked Rust `(name, version, checksum)` tuples in CycloneDX `serialNumber` seed; added explicit `SOURCE_DATE_EPOCH` repeatability & variation assertions in `--self-test`. | `generate_sbom.py --self-test` PASS. |
| `tests/test_import_hygiene.py`, `tests/test_ci_workflows.py` | Regression tests | Added `test_native_engine_load_model_and_create_context_use_imported_os` and `test_workflow_container_images_are_digest_pinned`. | `85 passed in 6.44s` (with `NO_PROXY=127.0.0.1,localhost`). |

---

## 2. Whole-Repository Consolidation Audit Findings (Non-Deleted / Escalated)

### 2.1 Line-Count Gate Compliance (`<1000` hard ceiling, `<800` target)

Full scan across 1,000 tracked files (`git ls-files`), excluding binaries, lockfiles, `.patch`, `.json`, and historical `docs/measurements/**`:

- **Violations (`>=1000L`, non-owned — routed to `native-exec` via #12):**
  1. `rust/crates/zwaan-core/tests/v240_cross_vendor.rs` — **1,177 lines**
  2. `rust/crates/zwaan-core/tests/z3_scheduler_suite.rs` — **1,122 lines**
- **Owned files `>=800L` (below ceiling, watch list):**
  - `tools/packaging/cuda_substrate_cache.py` — **841 lines** (cohesive cache-key/verify module, stable and covered by `test_cuda_substrate_cache.py`; no churn needed now, split into `key`/`verify` helpers only if future edits push it past ~900L).
- **Non-owned source files closest to ceiling (`900–999L`, watch list):**
  - `rust/crates/zwaan-cli/src/bench_report/serving_ext.rs` (984L), `rust/crates/zwaan-core/src/adaptive_control/controller.rs` (979L), `rust/crates/zwaan-core/src/scheduler/policy.rs` (976L), `rust/crates/zwaan-core/src/distributed/placement.rs` (976L), `tools/validation/z9_external_hw_kit.py` (958L), `rust/crates/zwaan-core/src/planner/mod.rs` (954L), `rust/crates/zwaand/src/inprocess.rs` (952L), `rust/crates/zwaan-core/src/planner/native_plan.rs` (932L), `engine/include_internal/zwaan_admission.h` (916L), `engine/src/zwaan_qwen2_graph.cpp` (914L), `rust/crates/zwaan-core/src/planner/adaptive_cost.rs` (906L), `rust/crates/zwaan-cli/src/bench_report/sanitize.rs` (906L), `engine/src/zwaan_qwen2_eval.cpp` (906L), `engine/src/zwaan_kv_cache.cpp` (905L), `engine/src/zwaan_moe_split_prefill.cpp` (902L), `engine/src/zwaan_moe_split_hybrid.cpp` (900L).

### 2.2 Stale Scripts, Duplicate Files & Unused Workflow Inputs

| Item | Evidence | Status / Recommendation |
|---|---|---|
| `scripts/p3_local_qwen4_verify.py` (369L) | One-off `v2.4.0` Phase III post-reboot RTX 3050 Ti script; references `tests/test_native_libargus.py`, `ARGUS_*`, and `REPO/.venv/bin/pytest`. | **Retained** because historical `docs/measurements/v240-phase3-2026-12-04/HARDENING_REPORT.md:11` links to it. Recommend archiving under `docs/` or adding a deprecation banner in a future cleanup PR. |
| `scripts/compare_kv_tiers.py` (261L) | Referenced by `docs/kv-tier-evidence.md` and `docs/measurements/v250-2026-12-06/SUMMARY.md`. `--self-test` **PASS**. | **Retained** (active offline evidence verifier). |
| `scripts/eval_kat_paired_risk.py` (166L) | Covered by `tests/test_eval_kat_paired_risk.py` (`3 passed, 4 subtests passed`). | **Retained** (tested helper). |
| `.github/workflows/hardware-manual.yml:8,18` | Declares `workflow_dispatch.inputs.runner_label` yet hardcodes `runs-on: ubuntu-latest`. | **Minor dead input** — either wire `runs-on: ${{ inputs.runner_label }}` behind an allowlist (like `release-macos.yml:75`) or remove the input in a future maintainer-approved workflow PR. |
| `.github/workflows/validate-{cuda-substrate-cache,windows-cuda-cache,z52-fast-gates}.yml` | Manual `workflow_dispatch` validators from Z5.2 / issue `#48`. | **Consolidation candidate** post-`v0.1.0` GA once cache workflows prove stable across releases; keep until then. |
| Duplicate SHA-256 files (`>100 B`) | 7 duplicate groups found repo-wide: (1) `.reuse/LICENSES/Apache-2.0.txt` == `LICENSE` (and now `LICENSES/Apache-2.0.txt`, expected); (2) `assets/branding/zwaan.png` == `org-profile-zwaan-labs/assets/branding/zwaan.png` (expected org mirror); (3–7) 5 identical pairs inside `docs/measurements/**`. | **Zero unauthorized duplicates** in source code. Historical `docs/measurements/**` left untouched per guardrail. |
| `zwaan/_cli.py:36` vs `zwaan/_native_loader.py:39` | `.so.1` searched before `.so` in `_cli.py`, reversed in `_native_loader.py`. | Harmless in wheels (only `.so.1` shipped); optional follow-up to share one constant. |
| `tools/github/` scripts | All 9 Python scripts + `config/*.json` documented in `tools/github/README.md`, dry-run by default. | Active admin tooling; retained. |

### 2.3 Legacy `ARGUS` Naming & Reference Layer Inventory (`e5c3b3f`)

Exact count of `ARGUS_[A-Z0-9_]*` lines in `rust/ engine/ zwaan/ scripts/ tools/` at `e5c3b3f`: **155 lines** (matches `g5-legacy-retirement-audit.md` post-B.5 count). Top non-historical files with case-insensitive `argus` matches:

- **Reference/Oracle (excluded from `MANIFEST.in`, gated by G5 / `#43`):** `include/argus_engine.h` (222), `engine/src/argus_abi_compat.cpp` (142), `tests/test_native_libargus.py` (73), `engine/src/llama_ref_lifecycle.cpp` (24), `engine/src/llama_ref_internal.h` (12), `integrations/llama.cpp/argus.patch` (preserved untouched), `argus_cache/csrc/**` (24 files).
- **Active compat / naming debt (non-owned, escalate to `native-exec` / `docs-community`):** `rust/crates/zwaan-core/src/engine/ffi.rs` (43), `rust/crates/zwaan-core/src/command/mod.rs` (38 — incl. `ARGUS_VOC_DIR` at L544), `engine/CMakeLists.txt` (35), `rust/crates/zwaan-core/src/command/binary.rs` (17), `rust/crates/zwaan-cli/src/profile.rs` (15), `rust/crates/zwaand/src/supervisor.rs` (10), `rust/crates/zwaand/src/openai_validate.rs` (8).
- **Legacy reference tests/tools:** `tests/cpp/test_{ggml_decode_attention,argus_p3_policy,argus_admission,argus_adaptive_mtp,argus_expert_stats,argus_hea_planner,ggml_split_attention,argus_p3_abort_rollback,argus_context_ownership}.cpp`, `tools/bench/{g1_fourway_native,g3p_kv_quality}.cpp`, `tools/diff_diag/argus_*.cpp`, `benchmarks/g1_fourway_bench.py`.
- **Negative guards (keep permanently):** `tests/test_import_hygiene.py`, `tools/packaging/build_native_wheel.py`, `tools/packaging/verify_provenance.py`.
- **G5 Readiness Verdict:** Still **`BLOCKED`** on removing `argus.patch` / `argus_cache/csrc/` / `llama_ref_*` until native replacement parity closes and `ci.yml` (`llama-cpp-patch-build`, `vulkan-compile`) + `nightly.yml` (`rocm-compile-only`) migrate off `argus.patch`.

### 2.4 Environment Variable & Default Consistency Audit

| Setting | Authoritative Default | Observed Values | Status |
|---|---|---|---|
| Gateway HTTP Port | `8090` (`rust/crates/zwaan-core/src/config/mod.rs:13`) | `zwaan/client.py:34` = `8090`; `scripts/systemd/zwaand.service:2` = `8090`; `scripts/setup_headless.sh:12` = **`8899`**; `docker/Dockerfile.*:67-68` = **`8899`** | **Inconsistent** (`8899` vs `8090`). Aligning `setup_headless.sh` or explicitly documenting container/headless override recommended. |
| Docker `zwaand` entrypoint | Non-loopback requires `allow_remote=true` + `>=16`-char `api_token` (`rust/crates/zwaan-core/src/config/validate.rs:36-52`) | `docker/Dockerfile.*:68` passes `--host 0.0.0.0 --port 8899` **without** `--allow-remote` or `--api-token` | **Startup mismatch** (fails closed until user overrides flags/env; document clearly in Dockerfiles and container guide). |
| `ZWAAN_*` vs `ARGUS_*` env vars | `ZWAAN_*` canonical | Active fallback `ARGUS_*` vars in `scripts/setup_headless.sh`, `scripts/uninstall_zwaan.sh`, `scripts/rocm_headless_bench.sh`, `rust/crates/zwaan-core/src/command/mod.rs:544` (`ARGUS_VOC_DIR`) | Documented transition compat; schedule deprecation notice before `v1.0.0`. |
| `LLAMA_CPP_REV` | `1579b02545274244eb159d204218d8dfab37baf0` | Consistent across `ci.yml`, `nightly.yml`, `publish-pypi.yml`, `release-windows.yml`, `release-macos.yml`, `windows-ci.yml`, `macos-ci.yml`, `docker/Dockerfile.*`, `scripts/build_backend.sh`, `windows_cuda_build_config.json`, `integrations/llama.cpp/README.md` | **Verified consistent.** |
| Product Version | `0.1.0-beta.5` / PyPI `0.1.0b5` / ABI `1u` | Consistent across `pyproject.toml`, `zwaan/__init__.py`, `rust/Cargo.toml`, `include/zwaan_engine.h`, `engine/CMakeLists.txt`, `SECURITY.md` | **Verified consistent** (`verify_provenance.py` + `test_python_version_matches_pyproject`). |
| CUDA Toolkit | `12.8.0` (CI/release) | `release-windows.yml`, `windows-ci.yml`, `publish-pypi.yml` = `12.8`; `docker/Dockerfile.cuda` = **`12.6.3`** (commented at line 4) | **Known drift** (noted in Dockerfile; align in future Docker PR). |

---

## 3. Remote Branch, Worktree, Label, Milestone & Settings Cleanup Recommendations (Owner-Gated — NOT Executed)

> [!IMPORTANT]
> No remote GitHub branches, PRs, labels, milestones, rulesets, or settings were mutated. All actions below require explicit owner review and verification that commits are merged or archived before deletion.

### 3.1 Remote Branches (`origin/*`, 16 non-`main` branches observed locally)

| Group | Branches | Recommendation |
|---|---|---|
| Merged/superseded sprint branches (verify merge ancestry with `git branch -r --merged origin/main` before deleting) | `origin/z7/pr1-foundation`, `z7/pr2-paged-kv`, `z7/pr3-native-serving`, `z7/pr4-adaptive-scheduler`, `z7/pr5-prefix-cache`, `z7/pr6-closed-loop`, `z7/pr7-validation-roadmap-closure`, `z77/governance-roadmap`, `z77/stabilization` | Delete after confirming zero open PRs target them and SHAs are reachable from `origin/main` or an archive tag. |
| Integration branches | `origin/integrate/z8-model-format-expansion`, `origin/integrate/z9-multi-gpu`, `origin/integrate/z10a-research-and-ledger` | Delete only after confirming `v0.1.0` / `origin/main` contains all commits (keep release tags immutable). |
| Dependabot branches | `origin/dependabot/github_actions/dorny/paths-filter-4.0.3` (already at `v4.0.3` in `ci.yml:54`!), `origin/dependabot/cargo/rust/libc-0.2.192` (already locked at `libc 0.2.192` in `rust/Cargo.lock`), `origin/dependabot/cargo/rust/tokio-1.55.0` (already locked at `tokio 1.55.0` in `rust/Cargo.lock`), `origin/dependabot/github_actions/taiki-e/install-action-2.91.5` | Close superseded `paths-filter-4.0.3`, `libc-0.2.192`, and `tokio-1.55.0` PRs; review remaining `install-action-2.91.5` bump through full CI (never auto-merge). |

### 3.2 Local Sprint Worktrees & Branches (`43` worktrees under `scratch/`, `42` local sprint branches)

After `sprint/z10f-integrated` is verified and merged by the owner:
- Remove obsolete local Z7/Z7.7/Z8/Z9/Z10-A/Z10-B worktrees (`scratch/wt-zwaan-z7*`, `z77*`, `z8*`, `z9*`, `z10a*`, `z10b*`) via `git worktree remove` after confirming clean `git status` and preserving any unmerged measurements.
- Keep `scratch/z10b-results/` and `scratch/z10f-*` measurement outputs until promoted into `docs/measurements/**`.

### 3.3 Labels, Milestones, Rulesets & Repo Settings (Owner-Gated)

1. **Labels:** Re-run `python3 tools/github/sync_labels.py --repo zwaan-labs/zwaan-inference` (dry-run first) to inspect drift against `tools/github/config/labels.json`. Do not pass `--prune` until unused labels are reviewed.
2. **Milestones:** Close superseded Z7/Z8/Z9/Z10-B milestones once `inventory`'s matrix confirms zero remaining unresolved milestone issues; keep a single `v0.1.0` release milestone and `v0.1.x` / `Z11+` follow-up milestone.
3. **Rulesets:** Apply staged split tag rulesets from `tools/github/config/rulesets.json` (`protect-release-tags-immutable` zero-bypass vs `protect-release-tags-creation`, replacing live ruleset `29885886`) via `configure_rulesets.py` dry-run then `--apply`.
4. **Repository Settings / Security:** Confirm Private Vulnerability Reporting (PVR), Dependabot alerts/security updates, and required `ci-gate` status check are enabled (check with `tools/github/audit.py`). Decide whether to configure a dedicated GitHub App for `pr-policy-gate` to eliminate shared `app_id: 15368` check-name spoofing exposure (documented in `.github/workflows/pr-policy.yml:10-11`).

---

## 4. F0 Routed Issue Triage (`#18, #41, #43, #49, #50, #60` — Ref `453e6ed`)

| Issue | Status | Finding / Disposition |
| ---: | --- | --- |
| `#18` | `UNRESOLVED` (`APPROVAL`) | Risk 1 (`pr-policy.yml:32` per-owner concurrency) already landed (`ec940cf`). Risk 2 code inspection (`tools/github/pr_policy_check.py:367-379`): `PATCH` fallback to `POST` on `403`/`404`/`422` is unit-tested (`test_sync_check_run_upserts_in_place_and_falls_back_on_cross_suite_403`); live GitHub PR UI staleness check and Risk 3 (dedicated App vs shared `app_id: 15368`) remain maintainer-gated. |
| `#41` | `UNRESOLVED` (`APPROVAL`) | Wheel size cap active (`linux_x86_64` built at `14.26 MiB` vs `95 MiB` cap). PEP 503 `--find-links` index tooling / GH Release publishing and `GGML_CPU_ALL_VARIANTS=ON` SSE4.2 audit remain open (owner-gated publish). |
| `#43` | `APPROVAL_BLOCKED` | G5 deletion remains `BLOCKED` pending `#26/#27/#28`, independent Vulkan/ROCm native CI oracles, and maintainer approval. Safe cleanup done here: `repository.json:3`, `setup_headless.sh` comments, `build_backend.sh` fallback dedup. `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT` live in `rust/crates/**` (routed to `native-exec` via #20). |
| `#49` | `UNRESOLVED` | No CUDA `.cu` cold-rebuild matrix sharding or `ccache`/`sccache` is wired in workflows today; defer implementation until post-RC CI cost review (avoid churning `publish-pypi.yml` cache keys during Z10-Final). |
| `#50` | `APPROVAL_BLOCKED` | `publish-pypi.yml` still runs `dnf install` for CUDA `12.8` RPMs; `docker/Dockerfile.cuda` remains on `12.6.3`. Pre-baked GHCR `manylinux_2_28+cuda-12.8` image publishing & `@sha256` pin require maintainer approval. |
| `#60` | `UNRESOLVED` | Policy doc, `AGENTS.md`, and weekly `compatibility-discovery.yml` landed (`ec940cf`). `tools/validation/compatibility_discovery.py` skipped per #23 (owned by `arch-inventory`). |
