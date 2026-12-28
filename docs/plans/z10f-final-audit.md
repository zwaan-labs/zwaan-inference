# Zwaan Inference Z10-Final — Independent Final Audit v4 (F10)

- **Auditor:** `verifier` (read-only independent gatekeeper; zero product source edits)
- **Branch / Evaluated Commit:** `sprint/z10f-verify` / `sprint/z10f-integrated` @ `b98085c9876584ff89ed9e294afc317cac192faf`
- **History / Linearity:** `162` linear Conventional Commits over `origin/main` (`b9894d9c..b98085c`), `0` merges, `0` `Co-Authored-By` / AI attribution trailers
- **Frozen Product Versions (untouched):** Python `0.1.0b5` (`dependencies = []`), Rust `0.1.0-beta.5`, `CHANGELOG.md` release headers untouched
- **GGML Substrate & ABI:** Unmodified upstream GGML `1579b02545274244eb159d204218d8dfab37baf0` (**`0` patches**; `pr33386` removed in `f43162f`); `ZWAAN_ENGINE_ABI_VERSION = 1u` (**`47/47`** frozen core exports) + additive `libzwaan_native_ext.so` (**`57/57`** exports, `ZWAAN_SPEC_SESSION_ABI_VERSION = 2u`), zero forbidden deps (`libllama`/`libmtmd`/`libgomp`/`libpython`/`liburing`)
- **Execution Mode:** Clean `git archive b98085c` CPU-only verification (`CUDA_VISIBLE_DEVICES=""`, `-j 2`, local laptop heavy GPU/CPU benchmarks suspended pending cooling maintenance) + independent Colab Tesla T4 (`SM75`) artifacts (`COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`, `zero_competitor_claims: true`)

## Verdict: **`CONDITIONAL GO`**

**Owner-gated `v0.1.0` release-candidate preparation is `CONDITIONAL GO`** strictly inside the verified stable envelope (`Linux x86_64 CPU`, tested NVIDIA `SM86` baseline + independent Colab `SM75`, `F16` KV default, all experimental/speculative levers OFF by default: `ZWAAN_SPEC_MODE_OFF`, `Q4_0` KV, `ZWAAN_CPU_REPACK`, `ZWAAN_PLE_CONT`, `ZWAAN_ENABLE_IO_URING=OFF`, `meta_controller_enabled`, `shadow_scratch_slots`). Zero P0 correctness, memory-safety, security, C ABI, CI-drift, or release-integrity regressions were detected at `b98085c`.

All prior F10v3 blockers/drifts are resolved: `pr33386` is removed (`f43162f`), `scratch/` is empty, all 5 workflow `EXT_SYM_COUNT` assertions match `57` (`b98085c`), `tests/cpp/test_zwaan_ext_c99_abi.c` resolves all `57/57` symbols at runtime (`4ecc0f6`), generated compatibility tables are synced (`ab538e2`), and all 3 GitHub Project #2 views are live-reconciled with `0` open issues marked `Done` and `Auto-close issue` disabled.

**Explicit `NO-GO` Boundaries:**
- Do NOT auto-tag, bump versions, merge `main`, close remote issues, or publish `v0.1.0` without explicit owner authorization.
- Do NOT enable speculative decoding by default on `Qwen4-35B-A3B` SM75 (`save_recurrent_snapshot` `xfer_us` overhead, `editing k=1 draft_len=0` `pos=29` & `nl k=4` `pos=1` MoE top-`k` divergences, `adaptive_auto` `fallback_events=0` in 32-tok horizon, unreached `ablation_groups`).
- Do NOT merge Colab `SM75` figures into RTX 3050 Ti `SM86` claims or make competitor superiority claims (`100 tok/s` is a research target only).
- Do NOT promote synthetic-only (`112` archs + `dflash2`/`eagle3`/`gemma4-assistant`), `PARTIAL` (`gemma4-moe`, `plamo2`), `HARDWARE_BLOCKED`, or `bitnet` GPU (`UNSUPPORTED`) surfaces to stable GA.

---

## 1. Deliverable & Issue Matrix (`35` Open Issues, `0` Remote Closures)

Sources: [`z10f-issue-evidence-matrix.{md,json}`](z10f-issue-evidence-matrix.md) (`cd0e4803`) & [`z10f-project2-reconciliation.{md,json}`](z10f-project2-reconciliation.md) (`cd0e4803`):

- **`35` open issues (`0` open PRs):** `VERIFIED_RESOLVED: 0`, `DUPLICATE: 0`, `OBSOLETE: 0`, **`APPROVAL_BLOCKED: 9`**, **`HARDWARE_BLOCKED: 4`**, **`UNRESOLVED: 22`** (`25` per-AC rows; all `22` 4-bucketed).
- **Remote closure readiness (`0` remote closures performed):** `#60` and `#32` `READY_TO_CLOSE_ON_MAIN_MERGE`; `#61` `ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE`; `#39` `KEEP_OPEN_MANDATORY_AC_REMAINING` (`2` gaps left: `#27` hybrid arms + local RTX 3050 Ti `64K` / MoE-CPU).
- **Live GitHub Project #2 (`zwaan-labs/projects/2`, verified read-only):** `107` total cards (`44` issues + `63` PRs), **`0` open issues marked `Done`** (all `9` `Done` issues `25,40,46,48,57,64,67,81,94` confirmed `CLOSED`), `Auto-close issue` **`enabled: false`**. Views: `views/1` `Development Board` (`BOARD_LAYOUT`, `35` open), `views/2` `Dependencies` (`TABLE_LAYOUT`, `14` PRs), `views/3` `New Features / Roadmap` (`TABLE_LAYOUT`, `35` open).

---

## 2. Canonical Model Registry (`159` Architectures, `33` Primitives)

Source: [`docs/architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) (`c0b1533f`, synced to `README.md`/`README_TR.md`/`matrices-and-limitations.md` in `ab538e2`):

- **Top-level (`159`):** **`VERIFIED_REAL_MODEL: 45`**, **`VERIFIED_SYNTHETIC: 112`**, **`PARTIAL: 2`** (`gemma4-moe`, `plamo2`), **`UNSUPPORTED: 0`**.
- **Primitives (`33`):** `VERIFIED_REAL_MODEL: 29`, `VERIFIED_SYNTHETIC: 4` (`chunked_local_attn`, `moe_grouped_topk`, `mla_latent_kv`, `diffusion_lm`).
- **Per-backend (strictly separated):**
  - `cpu_x86_64`: `45` real, `112` synth, **`2` partial** (`qwen4exp` real `CPU ngl=0` ablation unreached at `max_wait_s=900`; `plamo2`).
  - `cuda_sm75` (`COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`): `43` real, `114` impl-unverified, `1` partial (`plamo2`), `1` unsupported (`bitnet` fail-closed).
  - `cuda_sm86` (RTX 3050 Ti, unchanged): `7` real, `12` synth, `137` impl-unverified, `2` partial, `1` unsupported.
  - `metal` / `vulkan` / `rocm`: `158` `HARDWARE_BLOCKED`, `1` `UNSUPPORTED` (`bitnet`).
- **Recent real SM75 additions:** `modern-bert` (`ChrisGVE/gte-modernbert-base-Q8_0-GGUF @ 63545771`, `cosine_sim=0.99276699`), `t5` (`flan-t5-small`), `qwen2vl` (`Qwen2-VL-2B-Instruct`), `bitnet` (CPU `I2_S->TQ2_0`, GPU fail-closed), `mobilellm`, `lfm3`, `qwen4exp` (incl. `blk.40` `NativeMtpDrafter` `15/15 rc=0`, default-OFF opt-in). Companion drafters `dflash2`, `eagle3`, `gemma4-assistant` remain honest `VERIFIED_SYNTHETIC` (`unsloth` `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` fails closed identically in `probe()` & `load()` with `"missing DFlash2 tensor: enc_output_norm.weight"`).

---

## 3. Independent Clean-Archive Test & CI Matrix (`b98085c`)

All local checks executed in clean `/tmp/z10f-f10v4-*` from `git archive b98085c` against unmodified `scratch/z66-results/backend-base` (`1579b02`, `CUDA_VISIBLE_DEVICES=""`, `-j 2`; all temp dirs removed):

| Gate / Suite | Execution | Result | Exact Measured Output |
| --- | --- | --- | --- |
| Release build (`15` targets) | Live (`b98085c`) | `PASS` | `F10V4_REL_WARN=0` |
| `nm -D` exports & `ldd` closure | Live (`b98085c`) | `PASS` | `F10V4_ENG_SYMS=47`, `F10V4_EXT_SYMS=57`, `LDD_BAD=NONE` (both libs) |
| `test_zwaan_c99_abi` | Live (`b98085c`) | `PASS` | `impl=zwaan_native backend=cpu devices=1` |
| `test_zwaan_ext_c99_abi` (`4ecc0f6`, `-pedantic`) | Live (`b98085c`) | `PASS` | `57/57 symbols, 5/5+ngram ABI_MISMATCH, zero forbidden deps` (all indices `0..56` resolved) |
| `test_zwaan_spec_controller` | Live (`b98085c`) | `PASS` | `48 PASS, 0 FAIL` (Rel + ASan/LSan/UBSan `0` findings) |
| `test_zwaan_spec_dflash2` | Live (`b98085c`) | `PASS` | `31 PASS, 0 FAIL` (Rel + ASan/LSan/UBSan `0` findings) |
| `test_zwaan_spec_mtp` | Live (`b98085c`) | `PASS` | `pass=747 fail=0` (`c3a_*` & `bug2_ple_{std,fa}` all `0`, Rel + ASan) |
| `test_zwaan_spec_ngram` | Live (`b98085c`) | `PASS` | `pass=141 fail=0` (Rel + ASan/LSan/UBSan `0` findings) |
| `test_zwaan_spec_sidecar` | Live (`b98085c`) | `PASS` | `pass=52 fail=0` (Rel + ASan/LSan/UBSan `0` findings) |
| `test_zwaan_z4_hybrid` | Live (`b98085c`) | `PASS` | `327 PASS, 0 FAIL` (`worst_max_abs=0.000e+00`) |
| `test_zwaan_expert_cache` | Live (`b98085c`) | `PASS` | Rel `enq=255 done=255 evict=255 fail=0 parity=0.00e+00 max_eval_ns=238`; ASan `enq=294 done=294 evict=294 fail=0 max_eval_ns=1008` |
| `test_zwaan_engram_async_io` | Live (`b98085c`) | `PASS` | `4/4` suites OK (Rel + ASan/LSan/UBSan `0` findings) |
| `test_zwaan_ple_storage` | Live (`b98085c`) | `PASS` | `O_DIRECT verified` (Rel + ASan/LSan/UBSan `0` findings) |
| `test_zwaan_moe_split_groups` | Live (`b98085c`) | `PASS` | `[vram-margin] 4G=102M..24G=2048M`, `uniform-k1-parity OK` (Rel + ASan) |
| `test_zwaan_z72_paged_kv` | Live (`b98085c`) | `PASS` | `297 passed, 0 failed` (Rel + ASan; `[WARN]` SWA FA parity skipped w/o GPU) |
| `ASan+LSan+UBSan` build (`F10V4_ASAN_WARN`) | Live (`b98085c`) | `PASS` | `0` warnings, `10/10` suites clean (`0` findings/leaks) |
| Full CPU `pytest -q` | Live (`b98085c`) | `PASS` | `265 passed, 25 skipped, 4 subtests passed in 14.99s` |
| `generate_compat_docs.py --validate-only` + `--check` | Live (`b98085c`) | `PASS` | `159/33/44`; `README.md`, `README_TR.md`, `matrices-and-limitations.md` `3/3 OK` |
| `verify_provenance.py --self-test` | Live (`b98085c`) | `PASS` | `live files_checked=1355, negative_cases=7` |
| `generate_sbom.py --self-test` | Live (`b98085c`) | `PASS` | `rust_pkgs=149, py_runtime_deps=0, ggml_rev=1579b0254527, ggml_patches=0` |
| Workflow `51 -> 57` check (`b98085c`) | Live (`b98085c`) | `PASS` | `5/5 OK_57` (`ci`, `macos-ci`, `release-macos`, `windows-ci`, `release-windows`), `0` stale `51` |
| `uvx reuse lint` | Carried (`#446`) | `CARRIED` | `0f5fc9d`: `1346/1346` REUSE 3.3 (`Apache-2.0, MIT`, `0` errors; `0` license/code edits since `0f5fc9d` except `test_zwaan_ext_c99_abi.c` + workflows + doc tables) |
| `sdist` / `wheel` / `twine` / `auditwheel` / venv | Carried (`#446`) | `CARRIED` | `0f5fc9d`: `sdist 1024147 B`, `wheel 15.00 MiB` (`_lib/libzwaan_native_ext.so.1` + 5 headers), `twine check --strict PASSED`, `auditwheel linux_x86_64`, clean venv `RUNTIME_REQS=[]`, uninstall clean |
| `cargo-audit` / `cargo-deny` / `syft` / `cosign` | Probed (`b98085c`) | `ABSENT` | Not installed in local `PATH`/`~/.cargo/bin`; `0` lockfile diff vs `c6f5e8c` (`cargo-audit 0.22.1` carried `EXIT=0`, `cargo-deny 0.19.0` known `bans` false-positive) |

---

## 4. Matched Performance & Colab SM75 Spend (`COLAB_INDEPENDENT_HW`)

All figures from immutable JSONs under `docs/measurements/z10f-colab-sm75/` (`is_rtx_3050_ti: false`, `zero_competitor_claims: true`, `100 tok/s` research target only):

- **Spend & live teardown (`closure-phase-d-spec-v2/cu_accounting.json`):** **`9.86 CU`** cumulative F1 spend, **`994.79 CU`** balance left, `session_terminated: true`, `No active sessions found on server.`, `active_assignments: 0`, `usage_rate_hr: 0.0`.
- **Native `Qwen4-35B-A3B UD-Q4_K_M` (`ec_slots=2048`, unmodified `1579b02`, `trunk=40/40/320.0`, `swap_d=0`):**
  - Wave 3B-R3 (`closure-wave3b-r3-native/`): `ctx=8192/pp=512` warm `[18.87, 23.04, 25.50]` (mean **`22.47 dec / 71.43 pp`**, `ec_hr=0.9614`, `amort=45.49x`, **`32/32` exact vs `llama.cpp --cpu-moe --op-offload 0` `13.135 tok/s`**).
  - Phase D Part 1 (`closure-phase-d-competitive/`): `ctx=512/64` `16.21` (`+24.1%` vs `oo=0`), `ctx=2048/256` `12.44` (`-11.2%` vs `oo=0`, `-17.5%` vs `oo=1`), `ctx=8192/512` **`18.11`** (`+42.7%` vs `oo=0 12.695`, `32/32` exact; `+18.7%` vs `oo=1 15.259`).
  - `ec_slots` A/B/A (`closure-phase-d-spec/`): resolved Part 1's `-28.4%` drop as OS page-cache / `majflt` coldness (`aba_1_2048` `6.94`, `majflt=10801`; warm `aba_2_0` **`16.68`** vs warm `aba_3_2048` **`17.17`**, **`-2.9%`**).
- **Real Speculative SM75 (`closure-phase-d-spec/` + `closure-phase-d-spec-v2/`):**
  - `blk.40` `NativeMtpDrafter`: `15/15 rc=0`, zero crash/OOM/swap, acceptance `code 100.0%`, `rep 87.5%`, `editing 87.5%`, `reasoning 76.5%`, `nl 50.0%`.
  - Phase 2 Bug #1 fixed (`probe == load` both reject `unsloth` `MTP/dflash` with `"missing DFlash2 tensor: enc_output_norm.weight"`).
  - `adaptive_auto`: `15/15 rc=0` (skips incompatible companion, warms `native_baseline_tok_s` means `14.82–17.64`, per-rep `12.07–17.70`), `fallback_events=0` within 32-tok horizon.
  - `save_recurrent_snapshot` `xfer_us` exposed: `adaptive_auto` `671.7–945.7 ms`, `ngram_force` `399.5–802.8 ms`, `native_mtp_force` `2119.6–2714.1 ms` (explains why speculative is net slower than native today: `3.35–5.14` MTP / `4.18–6.42` N-gram vs `11.28–13.47` warm native).
  - `first_div`: `nl k=1` `pos=null`; `nl k=4` (`blen=5`) `pos=1` (`13` vs `15`, margin `0.218262`); `editing k=1` (`blen=1, draft_len=0`) `pos=29` (`39752` vs `12996`, margin `0.423176`).

---

## 5. Physical vs. Synthetic Coverage & Honest Gaps

- **Still `[UNVERIFIED]` / open:**
  1. Phase 2 `ablation_groups` (`repack=0`/`oo=0`/`fa=0`/`CPU ngl=0` on real `Qwen4-35B-A3B` SM75) not reached at `max_wait_s=900`.
  2. `adaptive_auto` `fallback_events=0` across 32-tok horizon (needs shorter window or longer `max_new` verification).
  3. SM75 `editing k=1 (draft_len=0)` `pos=29` and `nl k=4` `pos=1` MoE top-`k` routing sensitivity (speculative stays default-OFF).
  4. Real `DFlash2` (`incoai`/valid `enc_output_norm.weight`), `EAGLE-3`, `Gemma4-Assistant`, real `--ple` external GGUF, multi-layer DeepSeek-V4.1, Win32 `FILE_FLAG_NO_BUFFERING`/`VirtualLock`/WDDM, and Linux `io_uring` (`ZWAAN_ENABLE_IO_URING=ON`).
  5. Local RTX 3050 Ti `SM86` post-cooling re-verification, `plamo2` non-degenerate real checkpoint, physical Metal/Vulkan/ROCm/multi-GPU/ARM64/L4/A100/H100/Blackwell, and Windows post-`beta.2` SM86 artifact parity.

---

## 6. Repo Cleanup, Docs & Supply-Chain Integrity

- **Line-count scan (`b98085c`):** **`0` code/doc files `>=1000L`**; `20` in `950–999L` (max `987L` `tests/cpp/test_zwaan_spec_ngram.cpp`, `zwaan_moe_split_hybrid.cpp` `984L`, `zwaan_expert_cache_lfu.cpp` `982L`, `zwaan_qwen2_create.cpp` `979L`); `62` in `800–949L`. `README.md` **`304L`**, `README_TR.md` **`304L`** (`<450L`).
- **Cleanup:** `git ls-tree -r --name-only b98085c scratch/` **`EMPTY`**; `0` `pr33386` patch files (only archival `integrations/llama.cpp/argus.patch` + immutable evidence logs); all prior `docs/measurements/**` dirs intact.
- **Community & drafts:** All `8/8` owner-verified community URLs verbatim in `README.md`, `README_TR.md`, and `docs/community/outreach-tracker.md` (`0` broken relative links); `docs/releases/v0.1.0-draft.md` (`DRAFT`) and `docs/visibility-drafts/community-announcements.md` (`DRAFT / DO NOT POST`).
- **Supply chain:** REUSE `1346/1346` (carried `#446`), SBOM clean (`py_runtime_deps=0`, `ggml_patches=0`), `0` forbidden deps; `cargo-audit`/`cargo-deny`/`syft`/`cosign` absent locally (run in release CI / maintainer machine). Note `D-ABI-1..3` & `D-SUB-4` owner tracks remain explicit.

---

## 7. Consolidated Owner Approval Packet

All local work is finished and stopped cleanly. **Zero remote mutations below have been performed** — each requires explicit owner approval:

1. **Git / branch integration:** `git push` `sprint/z10f-integrated` (at `b98085c` + this F10v4 audit commit) and merge to `main` via PR (preserving linear history, `0` `Co-Authored-By`).
2. **Release cut (`v0.1.0`):** Approve version bump (`0.1.0b5` / `0.1.0-beta.5` -> `0.1.0`), `CHANGELOG.md` release header, signed `git tag -s v0.1.0`, split tag ruleset (`29885886`), multi-platform release CI (`manylinux_2_28` CUDA 12.8 `#50`, Windows, macOS, `SHA256SUMS`, SBOMs, `attest-build-provenance`), GitHub Release, and PyPI publish.
3. **Remote issue & branch lifecycle:** Close `#60` and `#32` on `main` merge, review `#61` (`ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE`), keep `#39` open (`2` ACs left), and clean merged remote sprint branches.
4. **Optional follow-ups (separate budgets/sessions):** Phase 2 `ablation_groups` + `fallback_events` horizon check + valid companion DFlash2/EAGLE-3/Gemma4-Assistant benchmarks on Colab; post-cooling RTX 3050 Ti retests; `#43` (`ARGUS_*` legacy) & `#68` (schema-v3) deprecation decisions; live `cargo-audit`/`cargo-deny`/`syft`/`cosign` sign-off; Z-Reset maintenance mode; posting approval for `community-announcements.md`.
