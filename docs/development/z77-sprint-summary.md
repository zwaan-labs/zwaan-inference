# Z7.7 Sprint Summary (Issue Resolution, Stabilization & Governance)

- **Base:** `origin/main @ 08afb971afa1d4bfeefb82f704fd7379e9880a56` (after PR `#110` `--rebase` onto `6c909ff7` / `v0.1.0-beta.5 @ d0ec16d6`)
- **Integrated PR stack (normal CI + `--rebase`, zero `--admin` / direct push / version bump / release):**
  1. **PR `#110` (`z77/stabilization`, MERGED -> `08afb971`):** `7` atomic commits (`7724b66`..`08afb97`); `z77-verifier` PASS (`#97` + `#100`); Linux `ci 51970378588`, Windows `windows-ci 51970378615` (`160683678748`), macOS `macos-ci 51972220686` (`arm64 xcode-27` + `x86_64 macos-15-intel` + cross-platform parity) all **PASS**.
  2. **`z77/governance-roadmap` (PR 2, rebased onto `08afb971`):** issue reconciliation ledger, sprint summary, roadmap governance, external HW & IP/license gates.
- **Global coordination:** `scratch/global-coordination/` (`base.json`, `ownership.json`, `integration-queue.json`, `status/{z77,z8,z9,z10a}.json`, `requests/`, `handoffs/`, `coord_ctl.py`, `hw_lock.sh` prio `1–6` with `pid_starttime_ticks`) over `/tmp/zwaan-global-hw.lock`.
- **Verdict:** **`GO` / `CLOSED`** (upon PR 2 CI + `--rebase` merge; post-merge `main` verification and global `base.json` broadcast to `z8`/`z9`/`z10a` executed).

## 1. Complete GitHub Issue Reconciliation (`40 -> 35` Open)

Full ledger: [`docs/development/z77-issue-reconciliation.md`](z77-issue-reconciliation.md) (baseline `40` open, `4` previously closed, `47` merged PRs, `7` open discussions; `0` unclassified, `0` unscheduled, `0` ownerless).

- **Closed with verified evidence (`5` issues):** `#40` (`RESOLVED_VERIFIED`), `#46` (`RESOLVED_VERIFIED`), `#48` (`RESOLVED_VERIFIED`, Layer 1 complete; `beta.4` `51263652387` = cache miss/cold build/save, `beta.5` `51926060744` = warm hit), `#67` (`DUPLICATE_OR_SUPERSEDED` by `#71` + `#42`; `#42` link updated), and **`#81`** (`RESOLVED_VERIFIED` via PR `#110` `836d8df`, Windows CI `51970378615` / `160683678748`).
- **Retained open (`35` issues):** `100%` assigned to roadmap milestones `#2`–`#7` and `priority:*` labels. `#68` stays **OPEN** honestly (`3/4` acceptance items verified via PR `#110` `0ae29aa`; `DEFAULT_KV_CACHE_TYPE` schema-v3 retirement moved to Milestone `#3 Z8` alongside `#43`).
- **Disjoint filesystem handoffs written:** `handoffs/z77-to-z8-issues.json` (`15`), `handoffs/z77-to-z9-issues.json` (`4`), `handoffs/z77-to-z10a-issues.json` (`9`; `#72` FerrousLLM owned exclusively by `z10a`).

## 2. Verified Stabilization Commits (Merged in PR `#110` -> `08afb971`)

| Merged SHA | Area | Root Cause & Fix | Regression Test / CI Proof |
|---|---|---|---|
| `7724b66` | `zwaand/src/lock.rs` (`163L`) | `close(fd)` alone left `flock` held when parallel test threads inherited the fd during `fork()`/`posix_spawn()` (macOS ARM64 flakes `pid=7491`/`7429`). Added EINTR-retried `flock(LOCK_UN)` in `InstanceLock::Drop`, preserving `FD_CLOEXEC` & crash safety. | `drop_unlocks_even_when_open_file_description_is_duplicated` & `exclusive_lock_blocks_second_acquire_until_dropped` **PASS** on `macos-ci 51972220686` (`arm64 xcode-27` `160689548017` + `x86_64` `160689547988`) |
| `8bbc79e` | `config.rs`, `planner/mod.rs`, `native_plan.rs`, `command/mod.rs` | `ram_reserve` (GiB) was omitted from `UniversalPlanRequest`/admission and passed unscaled to `ARGUS_RAM_RESERVE_MIB`; explicit GPU `device_mode` + huge `vram_reserve_mib` silently fell back to CPU (`READY_UNEXPECTED`). Fail closed while preserving `auto` CPU fallback when RAM fits. | `impossible_ram_reserve_fails_closed_even_on_cpu_and_upstream_fit`, `explicit_gpu_vram_reserve_conflict_fails_closed_while_auto_falls_back_to_cpu` |
| `836d8df` | `golden_fixtures.rs` (`790L`) | `#81` non-sparse NTFS `set_len(65 GB)` disk-full flake. Added `#[cfg(windows)]` `FSCTL_SET_SPARSE` matching `v240_cross_vendor.rs:84-122`. | Windows CI `51970378615` / `160683678748`: `golden_fixtures` `6/6`, zero `ERROR_DISK_FULL` (`#81` closed) |
| `0ae29aa` | `api_models.rs`, `inprocess_plan.rs` | `#68` `/api/models/switch` LoRA planning passed raw `kv_cache_type` instead of `effective_native_kv_cache_type()` in native mode (schema v3 `DEFAULT_KV_CACHE_TYPE` kept intact; `#68` moved to Milestone `#3 Z8` with `#43`). | `direct_zwaand_defaults_legacy_kv_to_f16_and_enforces_reserves` PASS on Linux/Windows/macOS |
| `da00ee0` | `serving_ext.rs` (`685L`) | `scrub_text` leaked embedded `key=/path`/quoted/comma secrets; `validate()` omitted `eval_in_domain_sha256 != eval_out_of_domain_sha256`. | Expanded `scrub_pii_*` & `expert_residency_rejects_*` |
| `9838f1e` | `zwaan_paged_kv.h`, `zwaan_paged_kv_share.cpp`, `test_zwaan_z72_paged_kv.cpp` | `matches_non_domain()` omitted `a.compat_digest == b.compat_digest` on nested private forks (`__private_seq_`). Added equality check + test-only fault flag. | `test_nested_private_fork_rejects_compat_digest_mismatch` |
| `08afb97` | `planner/mod.rs` (`952L`) | `validate_explicit_ram_reserve()` accepted `NaN`/`Inf`/negative direct Rust floats; `use_upstream_fit` early return skipped explicit GPU `vram_reserve_mib` conflict. Fail closed on both. | `non_finite_or_negative_ram_reserve_and_upstream_vram_conflict_fail_closed` |

**Independently verified (local `z77-verifier` + PR `#110` cross-platform CI):**
- `47/47` `ABI_47_EXACT_MATCH` (`LC_ALL=C` Linux, `dumpbin` Windows `47`, Mach-O `arm64`/`x86_64` `47`), `ZERO_LIBLLAMA_ZERO_LIBGOMP`, `12/12` `ownership.json` match (`0` cross-swarm overlaps), all modified files `<1000L`, `0` `Co-Authored-By`.
- C++: `test_zwaan_c99_abi` **PASS** (Linux/Windows/macOS), `test_zwaan_z72_paged_kv` (CUDA RTX 3050 Ti + CPU icelake) **`479 passed, 0 failed`** (`rss_file_delta=0 KiB`, `max_abs_diff=0.000e+00`).
- Rust: `cargo fmt --all -- --check` **PASS**, `cargo clippy --workspace --all-targets -- -D warnings` **PASS**, `cargo test --workspace`: Linux **`185/0/7`**, macOS `arm64`/`x86_64` **`184/0/7`**, Windows **`176/0/7`**.
- **CI runs (PR `#110`):** Linux `ci` `51970378588` PASS, Windows `windows-ci` `51970378615` PASS, macOS `macos-ci` `51972220686` (`xcode-27` fallback after `51970378591` `macos-15` capacity cancel with `steps: []`) PASS + cross-platform CPU parity PASS.

**Deep audit proof (`scratch/z77-results/phase2_audit.md`):**
- `B_matched_prefix_fa_off`: **ZERO mask leakage** proven on both GPU and CPU (`max_abs=0.00000000` on poison check, same-`n_kv` ref check, and freed-`s0` check); drift is solely expanded-`n_kv` reduction order. Bonus finding: CPU `paged_kv=true, fa_off, n_threads_batch=8` timed out at `45s` vs `12s` total at `tb=4` (tracked for `Z10-A`).

## 3. Phase 3 — Project Governance Registered

- Updated [`docs/roadmap/post-alpha-backlog.md`](../roadmap/post-alpha-backlog.md): recorded **Z7.7**, **Z10-A vs Z10-B** split (`z10a` exclusively owns competitive technical research), **Competitive Intelligence & Open-Source IP Protection Program (Phases A–G)**, **Zwaan Commercial Strategy v1 (*Free Engine, Paid Expertise*)** (`Apache-2.0` core preserved; no binding prices, license changes, company formation, or launches), Benny Labs §9.3, and external HW gate cross-references.
- Updated [`docs/roadmap/release-strategy-v3.md`](../roadmap/release-strategy-v3.md) §6: Pre-Release IP, License & Provenance Integrity Gate.
- Updated [`docs/plans/z7-architecture-contracts.md`](../plans/z7-architecture-contracts.md): corrected stale `zwaan_model_get_info` and `gguf_bytes` disclosures.

## 4. Remaining Risks, Watchlist & `NOT_RUN`

- **`NOT_RUN` in Z7.7:** `#69` Windows `desktop_session` / NVML PCIe link speed & `sha256_via_tool` (no Windows host); physical `8–80 GB` / Metal / Vulkan / ROCm hardware (`#28`, `#42`, `#71`, hosted macOS Metal probe absent); `[ABI-APPROVAL-NEEDED #1/#2/#3]` deferred.
- **Maintainer policy item flagged by `z10a`:** `engine/patches/ggml-cpu-q40-repack-pr33386.patch` is applied in CPU CI/release workflows (`windows-ci.yml:99`, `macos-ci.yml:173`, etc.) while Z6/Z7 summaries state zero GGML patches — reconcile explicitly in `Z10-B`.
- **File-size watchlist (`<1000L`):** `zwaan_qwen2_lifecycle_seq.cpp` (`992L`), `config.rs` (`981L`), `zwaan_gguf_loader.cpp` (`966L`), `planner/mod.rs` (`952L`).
- **Low-severity deferred items:** other `set_len` test sites (`hardening_integration.rs:263` etc.), `serving_ext.rs` chained `a=b=/path` / `file://` edge cases, `#18` `pr-policy.yml` architecture items, CPU `fa_off tb=8` contention (`Z10-A`).

## 5. Integration & Coordination Outcome (`GO` / `CLOSED`)

PR `#110` (`z77/stabilization`) merged via `--rebase` after green Linux/Windows/macOS CI (`08afb971`), closing `#81` and updating `#68` (`3/4` done, schema-v3 deferred to `#43` in Milestone `#3 Z8`). `z77/governance-roadmap` completes Z7.7 integration. `z77` remains Global Integration Coordinator: sequence `z9` (`engine/CMakeLists.txt` owner) before `z8`'s additive CMake patch handoff; keep `z10a` research docs separate from `Z10-B` production optimizations; no auto-merge without explicit user approval.
