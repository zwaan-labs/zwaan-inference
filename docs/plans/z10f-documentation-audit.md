# Z10-F Documentation Audit & Community Readiness Reconciliation (`F6`, `F7`, `F11`)

> **Branch:** `sprint/z10f-docs` (base commit: `e5c3b3f97e4716f85dccf45314a1054b13dc6be1`).  
> **Scope discipline:** Zero edits to `pyproject.toml`, `rust/Cargo.toml`, `CHANGELOG.md`, `docs/measurements/**`, or `integrations/llama.cpp/argus.patch`. Zero version bumps, tags, releases, or external posts.  
> **Status:** Wave C3 final doc-sync complete on `sprint/z10f-docs` (synced to `a8ac61c`; generated compatibility tables refreshed for `44bf69d` registry `cpu_x86_64=35/64/9/51`, `--check` `3/3 OK`, F10 v2 `D-ABI-1..3`/`D-SUB-4` labels fixed). Ready for Phase 3 F10 final audit.

---

## 1. F7 Community Readiness Reconciliation (Reconciled w/ Commit `d855293`)

Commit `d855293` (already present at `e5c3b3f`) delivered `ACCESSIBILITY.md`, `docs/community/hardware-validation-program.md`, `docs/community/moderation-and-community-checklist.md`, `.github/ISSUE_TEMPLATE/benchmark_results.yml`, and `tools/github/config/moderation.json`, and updated `CONTRIBUTING.md`, `SUPPORT.md`, `hardware_report.yml`, and `README.md`. Reconciled without duplicating:

| Artifact | Status | Audit Finding / Action Taken |
| --- | --- | --- |
| `ACCESSIBILITY.md` | `PASS` | Honest CLI/API/doc scope; zero unsupported WCAG/508/EN 301 549 claims. |
| `CODE_OF_CONDUCT.md` | `PASS` | Contributor Covenant v2.1 with private reporting email. |
| `CONTRIBUTING.md` | `PASS` | PR limits, `role_name` exemption, AI disclosure, HW validation & moderation links. |
| `SUPPORT.md` | `UPDATED` | Added Z-Reset maintenance-first lifecycle heading + `benchmark_results.yml` voluntary zero-telemetry feedback link. |
| `SECURITY.md` | `UPDATED` | Kept `0.1.0-beta.5` / `0.1.0b5` untouched for `verify_provenance.py`; updated split loader paths (`zwaan_gguf_{loader,shards,kv,digest}.cpp`, `zwaan_safetensors_loader.cpp`) and `zwaand` `{auth,body_limit}.rs`. |
| `GOVERNANCE.md` | `UPDATED` | Cross-linked staged `tools/github/config/moderation.json` alongside `rulesets.json` (`29885886` untouched). |
| `.github/ISSUE_TEMPLATE/*.yml` | `PASS` | All 9 YAML files parsed cleanly (`blank_issues_enabled: false`); `hardware_report.yml` & `benchmark_results.yml` include zero-telemetry anonymization & honesty checklists. |
| `.github/PULL_REQUEST_TEMPLATE.md` | `PASS` | Preserves ABI/independence/AI-disclosure/measurement checklists. |
| `docs/community/hardware-validation-program.md` | `PASS` | Voluntary, opt-in, zero-telemetry; references `zwaan doctor --json`, `zwaan bench --share`, `z9_external_hw_kit.py`, `validate-macos.sh`, `validate-windows-gpu.ps1`, `nootxlm`, and `D-11`. |
| `docs/community/moderation-and-community-checklist.md` | `UPDATED` | Synced `Z-Reset` label and `verify_provenance.py` (`7/7`, `1000` files at `e5c3b3f`). |
| `docs/community/rust-contributor-tasks.md` | `UPDATED` | Marked Tasks 2 (`zwaan doctor` native diagnostics) and 3 (`zwaan bench --share` native in-process, `#40`) as `COMPLETED` with source citations. |
| `tools/github/config/moderation.json` | `PASS` | Valid JSON; `auto_apply: false`, `status: staged_for_owner_approval`. |

---

## 2. F6 Maintained Documentation Audit (`e5c3b3f` Code-Truth Verification)

### 2.1 Owned Files Updated

| File | Key Corrections / Additions |
| --- | --- |
| `README.md` | Added `GENERATED:COMPAT_TABLE_START/END` markers; fixed stale `Reference Subprocess (current default)` -> **Native In-Process default** (`config/mod.rs:362-363`, `cli.rs:99-104`); removed stale `G4+` wording on MoE/native rows; aligned `Tesla T4 SM75` (`NOT_TESTED` post-Z8), `L4/A100` (removed stale `alpha.3`), and Windows `beta.2`-only physical scope; noted SSE `"text"` vs `"content"`; linked `v0.1.0-draft.md` & this audit. |
| `README_TR.md` | Full parity sync with `README.md`: same `GENERATED:COMPAT_TABLE_START/END` markers, full 12-family synthetic list, default `inprocess + native`, hardware matrix alignment, missing `SUPPORT.md`/`ACCESSIBILITY.md`/`hardware-validation-program.md`/`moderation-and-community-checklist.md` links. |
| `docs/guides/architecture-and-adaptive-control.md` | Fixed stale SafeTensors note (`zwaan_safetensors_loader.cpp` IS wired in `engine/CMakeLists.txt`; runner wiring pending). |
| `docs/guides/cli-python-http-reference.md` | Verified 16 CLI subcommands (`cli.rs`); synced missing key flags (`start`, `tune`, `bench`), `inprocess`/`native` defaults, `PagedKvParams` location (`zwaan.native`, not `__init__`), flagged `zwaan/native.py` missing `import os` (`#14`), synced all HTTP routes (`api.rs:344-379`), and disclosed `/api/chat` SSE `"content"` vs `"text"`. |
| `docs/guides/config-and-troubleshooting.md` | Fixed env var names against `env.rs` & `engine/` (`ZWAAN_DEVICE_MODE` vs `ZWAAN_DEVICE_BACKEND`, full `ZWAAN_INPROCESS_*` names, `ZWAAN_ENGINE_MODE`, `ZWAAN_DEVICE_PCI_BUS_ID`, `ZWAAN_BACKEND_DIR`, `ZWAAN_NATIVE_ENGINE_LIB`, `ZWAAN_RUNTIME_DIR`, `ZWAAN_CPU_REPACK=native/zwaan/2`, `ZWAAN_HYBRID_SPLIT`, `ZWAAN_ROUTING_*`, `ZWAAN_PHASE_TIMERS`). |
| `docs/guides/matrices-and-limitations.md` | Added `GENERATED:COMPAT_TABLE_START/END` markers; fixed SafeTensors CMake status. |
| `docs/guides/benchmarks-security-and-contributing.md` | Added `1000` files count at `e5c3b3f` (`verify_provenance.py`); noted `CHANGELOG.md` frozen during Z10-F and linked `v0.1.0-draft.md`. |
| `docs/installation/building-from-source.md` | Fixed stale `0.1.0a5` wheel filenames/install commands -> `0.1.0b5`; added `D-04` interim `pr33386` patch honesty note. |
| `docs/installation/windows.md` | Added `D-04` interim `pr33386` disclosure + `Z6–Z10-B` `NOT_TESTED` scope. |
| `docs/installation/macos.md` | Added `D-04` interim `pr33386` disclosure (`release-macos.yml` `x86_64` / `macos-ci.yml`). |
| `docs/visibility-drafts/community-announcements.md` | Updated `929/929` -> `1000` files (`e5c3b3f`); added draft `v0.1.0` announcement section with `[PENDING: ...]` placeholders (explicitly `DO NOT POST`). |
| `docs/visibility-drafts/metadata-and-site.md` | Added `ACCESSIBILITY.md`, `SUPPORT.md`, `docs/community/*`, `z10f-documentation-audit.md`, and `v0.1.0-draft.md` to docs-site tree. |

### 2.2 Six Z10-B Flagged `"zero GGML patches"` Docs Reconciled (`b7-deliverables-index.md:47-53`)

All 6 remaining docs were updated in-place to preserve historical accuracy (*zero new patches; local Z6/Z7 benchmarks used unpatched `ggml-base`*) while explicitly noting pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch` remains `INTERIM_RETAINED` across CI/release CPU builds and `scripts/build_backend.sh:162` under `D-04`/`Z10B-40`:

1. `docs/plans/z7-architecture-contracts.md` (lines `5`, `357`, `379`)
2. `docs/development/z6-sprint-summary.md` (line `27`)
3. `docs/development/z7-sprint-summary.md` (line `36`)
4. `docs/plans/z9-final-handoff.md` (line `152`)
5. `docs/releases/v0.1.0-beta.5.md` (line `10` — historical note clarified without altering release history)
6. `docs/roadmap/post-alpha-backlog.md` (line `16`)

*(Historical sprint plans/handoffs `docs/plans/z5.2-execution-plan.md`, `docs/plans/z8-morning-handoff.md`, `docs/plans/z8-z9-z10a-handoff-notes.md`, and `docs/development/post-g3p-integration.md` also received archival snapshot banners per `#24`; `docs/guides/*` baseline headers updated to `e5c3b3f` and `ZwaanBlockQ4_0x8` opt-in graph wiring at `ec940cf` synced.)*

*(Historical `docs/measurements/**` logs and reports were NOT altered.)*

### 2.3 Additional Stale Docs Updated in Wave 2 (Per `#84` Explicit Scope Expansion)

| File | Line(s) | Status / Change |
| --- | --- | --- |
| `docs/getting-started/troubleshooting.md` | `15`, `28`, `33` | **UPDATED (`#84`):** Replaced stale Qwen2-only text with `159`-entry registry summary + continuous batching/paged KV; flagged `q4_0` KV `EXPERIMENTAL`; removed stale `ARGUS_RUNTIME_DIR`. |
| `docs/getting-started/quickstart.md` | `73` | **UPDATED (`#84`):** Clarified `qwen4exp` `PARTIAL` (`>=48 GB` RAM) and linked `compatibility-registry.json`. |
| `docs/api/c-abi.md` | `3`, `50`, `60` | **UPDATED (`#84`):** Fixed `46 -> 47` symbols (`zwaan_context_get_exec_stats`), `NativeModel.create_context`, and top-level `PagedKvParams` re-export. |
| `docs/hardware/compatibility.md` | `10`, `11`, `16` | **UPDATED (`#84`):** Synced independent Colab Tesla T4 `SM75` C0–C5 + `7b1bb91` rerun (`is_rtx_3050_ti: false`), cleared stale `alpha.3`/`alpha.4` labels on `L4/A100`, replaced `ARGUS_HIP` with `GGML_HIP`. |
| `docs/openai-compatibility.md` | `3`, `35`, `47` | **UPDATED (`#84`):** Noted default in-process native + SSE `{"content": d, "text": d}`, `Z10B-31` HTTP `400` fail-closed row, and `ZWAAN_*`-only `env.rs`. |
| `docs/packaging/pypi-readme.md` | `74–80` | **UPDATED (`#84`):** Synced `159`-entry registry counts, `D-04` `pr33386` `INTERIM_RETAINED`, `Q4_0` KV `EXPERIMENTAL` (`PPL 774.173`), and `D-11` caveat. |
| `docs/launch/PUBLIC_LAUNCH_DRAFTS.md` | `1–146` | Historical `v0.1.0-alpha.2` draft (`35` symbols, `ArgusBufferPool`, Qwen2-only) — **archival banner added** per `#24`. |
| `docs/MIGRATION_v2.2.md` | `1–66` | Historical ARGUS `v2.1.x -> v2.2.0` Turkish guide (`ev.data["text"]`, `argus` CLI) — **archival banner added** per `#24`. |
| `AGENTS.md` | `8`, `77` | **UPDATED (`#84`):** `0.1.0-alpha.5 -> 0.1.0-beta.5` line; cross-linked `compatibility-registry.json` and `pr33386` `INTERIM_RETAINED`. |
| `rust/crates/zwaan-cli/src/cli.rs` | `58`, `147` | Help text mentions `ARGUS_ADAPTIVE_MTP=1` (left untouched — `rust/**` out of scope; logged for follow-up). |
| `rust/crates/zwaan-cli/src/profile.rs` | `232` | Message mentions `ARGUS_DECODE_PROFILE=2` (left untouched — `rust/**` out of scope). |
| `rust/crates/zwaan-cli/src/tuner/{candidates.rs,mod.rs}` | `262`, `228` | Uses `ARGUS_RS_GPU_OPT` (left untouched — `rust/**` out of scope). |

---

## 3. Code-Example Verification Results & Real Bugs Found (`e5c3b3f`)

No heavy benchmarks were executed; all checks ran locally and cleanly against `e5c3b3f`:

| Check | Result | Details |
| --- | --- | --- |
| Strict C99 static ABI test (`tests/cpp/test_zwaan_c99_abi.c`) | **`PASS`** | `cc -std=c99 -Wall -Wextra -Werror -Iinclude ... -ldl` -> `PASS: zwaan C99 static ABI check ok` |
| C99 snippet from `docs/api/c-abi.md` | **`PASS`** | `cc -std=c99 -Wall -Wextra -Werror -c -Iinclude` compiled cleanly (`zwaan_engine_capabilities_t` layout matches header) |
| `ZwaanClient` Python example (`README.md`) | **`PASS`** | Tested against stdlib loopback mock HTTP/SSE server (`NO_PROXY=127.0.0.1,localhost`): `health()` + `chat_stream()` (`ev.data["content"]`) returned `'Hello world'` |
| `zwaan` Python API exports & signatures | **`PASS` (w/ 1 bug)** | `zwaan.__version__ == "0.1.0b5"`, `__all__` matches docs; `PagedKvParams` in `zwaan.native` only |
| `zwaan/native.py` AST audit (`NativeEngine.load_model`, `NativeModel.create_context`) | **`FAIL` (REAL BUG)** | **`zwaan/native.py:240,415`** calls `os.fsencode()` and `os.cpu_count()` without `import os` (`NameError` at runtime). Reported to `@consolidator` (board `#14` + addendum `#15`). |
| `zwaand` `/api/chat` SSE token schema audit | **Inconsistency** | `inprocess_http.rs:722-723` emits `{"content": d}` vs `chat_proxy.rs:591` emits `{"text": c_tok}`. Reported to `@native-exec` (board `#14`). |
| Relative Markdown link audit (28 core docs) | **`PASS`** | `0` broken relative links |
| YAML/JSON validation (`moderation.json` + 9 issue forms) | **`PASS`** | All valid |
| CLI/binary runtime `--help` smoke | `NOT_TESTED` | No prebuilt `zwaan` binary in docs-only worktree; CLI flags audited directly against `rust/crates/zwaan-cli/src/cli.rs` |
| `NativeEngine` end-to-end inference smoke | `NOT_TESTED` | No `.so` in docs-only worktree + blocked by `zwaan/native.py` missing `import os` (`#14`) |

---

## 4. Wave C3 Sync Status (`a8ac61c`) & Remaining Release-Time Placeholders

Resolved and injected in Step 3C (`c26e9fa`) + Wave C3 (`a8ac61c`):
1. **`<!-- GENERATED:COMPAT_TABLE_START --> ... <!-- GENERATED:COMPAT_TABLE_END -->`** regenerated via `tools/validation/generate_compat_docs.py` (`--mode readme` in `README.md` / `README_TR.md`, `--mode full` in `docs/guides/matrices-and-limitations.md`); `--check` passes **`3/3 OK`** (`159` archs: `34` `VERIFIED_REAL_MODEL`, `64` `VERIFIED_SYNTHETIC`, `10` `PARTIAL` incl. `plamo2` downgraded to `cpu_x86_64: PARTIAL` + `bitnet` CPU-only, `51` `UNSUPPORTED`; `cpu_x86_64=35/64/9/51`, `cuda_sm75=33`, `cuda_sm86=7` unchanged).
2. **F10 v2 `D-ABI-1..3` / `D-SUB-4` correction:** replaced inaccurate summaries in `docs/guides/matrices-and-limitations.md:314` and `docs/releases/v0.1.0-draft.md:66` with canonical labels from `docs/architecture/z10f-subsystem-abi-escalations.md`, cross-linked `docs/architecture/z10f-unsupported-partial-grouping.md` (`10 PARTIAL + 51 UNSUPPORTED = 61`), and framed owner-selectable timing tracks (`Pre-v0.1.0` / `v0.2.0 additive minor` / `Deferred`, not auto-deferred).
3. **Colab Tesla T4 (`SM75`) Wave B & closure recheck** synced (`3.70 CU` cumulative F1, `session_terminated: true`, `0` active, `is_rtx_3050_ti: false`; `33/34 OK`, `1/34 CPU_ONLY_OK` `plamo2` GPU non-finite + CPU `[0]*16` `90b44c0fdcab6576`; `gpt2` pure-GGML GELU probe `max_abs_cpu_vs_cuda=9.665489e-04`, `cpu_vs_tanh=9.666445e-04`, `cuda_vs_tanh=5.045401e-06`; dense `Q4_0` `493.87` vs `323.28 GF` `1.53×` / `unmod` `328.37` vs `196.81 GF` `1.67×`, real dense CPU bit-exact; unmod `1579b02` MoE `olmoe_q40` `134.59/49.62` & `132.46/57.41`, `olmoe_q4km` `107.40/42.18` & `107.37/41.79`, `77e4d280e5e8412f`; `pr33386` `INTERIM_RETAINED` / `REMOVAL_CANDIDATE` across both MoE & dense CPU `Q4_0`/`Q4_K` per `docs/plans/z10f-pr33386-removal-plan.md`).
4. **Wave A/B/C hygiene & reconciliation synced:** `RopeMode::Neox` fix (`44bf69d`, synthetic `429/0`; real re-check recommended for `falcon-h1`/`lfm2`), `zwaan_qwen2_layer_major.cpp` `head_at(il)` resolved (`9b03439`), `#32` `SmolLM2-135M` KV sparsity (`0.000%` zero, RLE/BP/BPXOR `0.992×` NO-GO, `Q8_0` `1.882×` `cos=0.999970`, `Q4_0` `3.556×` `cos=0.992400`), clean unmodified GGML `1579b02` ASan/LSan/UBSan `3/3` (`native_loader fds=6`, `paged_kv 302/0`, `expert_cache enq=267 done=267 fail=0 parity=0.00e+00 max_eval_ns=999`), `pytest` `262 passed, 24 skipped` (`0` leaked files), `reuse 1129/1129` (`c27d79f`), `0` code/doc files `>=1000L` (`40` raw measurement `*.json >=1000L`, `2` archive files `argus.patch` + `Cargo.lock`), `35` open issues (`0/9/4/22`, all `22 UNRESOLVED` individually reconciled, `#32/#60/#61/#39` AC-by-AC closure candidates), and Project #2 (`61` deterministic edits, `0` open->`Done`, `0` remote mutations).

Remaining genuine release-time placeholders (do NOT fabricate):
- Final release wheel/ZIP/tarball SHA-256 manifests and remote PyPI `0.1.0b5 -> 0.1.0` upgrade verification.
- Independent `verifier` F10 final verdict link (`docs/plans/z10f-final-audit.md`).
- Explicit maintainer approval for version bump, `git tag -s v0.1.0`, ruleset `29885886` split, `pr33386` removal, and external announcements (`D-08`, `D-09`).
