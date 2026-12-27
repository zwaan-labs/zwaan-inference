# Zwaan Inference Z10-Final — Independent Final Audit v3 (F10)

- **Auditor:** `verifier` (read-only independent gatekeeper; zero product source edits)
- **Branch / Evaluated Commit:** `sprint/z10f-verify` / `sprint/z10f-integrated` @ `383212301d716131cf56c4856e8e7e5744731311`
- **History / Linearity:** `61` linear Conventional Commits over `e5c3b3f` (`91` over `origin/main` `b9894d9c`), `0` merges (`MERGES_OVER_E5C=0`, `MERGES_OVER_B989=0`), `0` `Co-Authored-By` / AI attribution trailers (`COAUTHOR_EXACT=0`, `COAUTHOR_WIDE` empty)
- **Frozen Product Versions (untouched):** Python `0.1.0b5` (`dependencies = []`), Rust `0.1.0-beta.5`, `CHANGELOG.md` release headers untouched
- **C99 Public ABI:** `ZWAAN_ENGINE_ABI_VERSION = 1u`, `47/47` frozen `ZWAAN_API` / `T zwaan_*` exports, `HEADER_PEDANTIC=OK`, `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `ZERO_PYTHON`, `NO_TEST_HOOKS_D=OK`
- **Execution Mode:** Lightweight CPU-only verification (`-j 2`, local heavy GPU/CPU benchmarking suspended pending cooling maintenance) + independent Colab Tesla T4 (`SM75`) artifacts (`COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`)

## Verdict: **`CONDITIONAL GO`**

**Owner-gated `v0.1.0` release-candidate preparation is `CONDITIONAL GO`** strictly inside the verified stable envelope (`Linux x86_64 CPU`, tested NVIDIA `SM86` baseline + independent Colab `SM75`, `F16` KV default, all experimental levers OFF by default: `Q4_0` KV, `ZWAAN_CPU_REPACK`, `ZWAAN_PLE_CONT`, `meta_controller_enabled`, `shadow_scratch_slots`). Zero P0 correctness, memory-safety, security, C ABI, or release-integrity regressions were detected at `3832123`, and all F10v2 summary-doc inconsistencies (`D-ABI-1..3`/`D-SUB-4` labels, `reuse` row `1149 / 1149`, `pr33386` apply-line count, `pytest` 3-file leak) are resolved.

**Explicit `NO-GO` Boundaries:** Do NOT auto-tag/publish `v0.1.0`, remove `pr33386` without owner approval (`INTERIM_RETAINED`, `REMOVAL_CANDIDATE` across both MoE and dense CPU `Q4_0`/`Q4_K` with all technical preconditions met), claim "zero GGML patches" while `pr33386` remains active, claim `plamo2` stability (GPU non-finite logits fail-closed + CPU `[0]*16`, downgraded to `cpu_x86_64: PARTIAL`), merge Colab `SM75` figures into RTX 3050 Ti `SM86`, or promote synthetic-only/experimental/blocked surfaces to stable.

**Mandatory Conditions Before Tagging/Publishing `v0.1.0`:**
1. Lead Maintainer approval for version bump (`0.1.0`), `CHANGELOG.md`, signed tag (`git tag -s v0.1.0`), split ruleset `29885886`, and `pr33386` removal PR ([`z10f-pr33386-removal-plan.md`](z10f-pr33386-removal-plan.md)).
2. Release-time multi-platform CI builds: green `manylinux_2_28_x86_64` wheel (`Dockerfile.manylinux-cuda128` draft `#50`), `release-windows.yml`, `release-macos.yml`, `SHA256SUMS`, deterministic CycloneDX/SPDX SBOM attachments, and `actions/attest-build-provenance`.
3. Legal/policy clearance (`IP-01..IP-09`, incl. CUDA 12.8 `cudart` audit) and explicit owner track choice (`Pre-v0.1.0` / `v0.2.0 additive minor` / `Deferred` — NOT auto-deferred) on `D-ABI-1..3`, `D-SUB-4`, plus `ARGUS`/legacy retirement (`#43`, `#68`).
4. Release-note disclosure of `plamo2` (`cpu_x86_64: PARTIAL`, GPU non-finite logits, CPU `[0]*16`), `gpt2` CPU/GPU divergence (pure-GGML `GGML_GELU_FP16` LUT vs CUDA `tanhf` F32), `olmoe_q40` step-1 near-tie (`+0.0301`, `Exact off==nat: False`), post-NeoX real-checkpoint re-check for `falcon-h1`/`lfm2` (`44bf69d`), and RTX 3050 Ti post-cooling re-verification.

---

## 1. Ten Closure-Wave Deliverables (`e5c3b3f -> 3832123`)

| # | Deliverable | Key Integrated SHA(s) | Status & Evidence |
| --- | --- | --- | --- |
| 1 | CI/Docker/REUSE/packaging parity + `pytest` leak fix | `9e5c69e`, `90dd94a`, `1f01bf4`, `803dbf8` | `PASS` — non-root `USER zwaan`, root `LICENSES/`, `pytest` `263/24` (`0` leaked files) |
| 2 | Wave-2 dense/MoE/MLA expansion (`+24` archs, `kimi-k2`, `MXFP4`) | `a1f804a`, `98d13c5` | `PASS` — `test_zwaan_arch_extra` `24 archs, 297/0`; `dense_moe_expanded` `793/0` |
| 3 | Hybrid/SSM/RWKV/BitNet E2E + HF norms + `RopeMode::Neox` | `51b5126`, `7f0a552`, `17301f1`, `44bf69d` | `PASS` — `hybrid_e2e` `429/0`, `hybrid_ssm` `225/0`, `z4_hybrid` `327/0` (aligned w/ `llama-model.cpp`) |
| 4 | `openelm` per-layer query heads (`head_at(il)`) + `gpt2` parity | `f2bc25d`, `9b03439` | `PASS` — all 4 `zwaan_qwen2_layer_major.cpp` sites updated; `gpt2` probe confirmed |
| 5 | `ZwaanBlockQ4_Kx8` repack + overflow/ISA guards + dense bench | `5031112`, `0454c16`, `53677cf`, `9b03439` | `PASS` — `adaptive_serving` `77/0`, `dense_q40_bench --smoke` clean |
| 6 | Rust `// SAFETY:` + `#![deny(clippy::undocumented_unsafe_blocks)]` + `#32` KV eval | `5031112`, `eab2490`, `9b03439` | `PASS` — `124` `// SAFETY:` lines, `#![deny]` on 4 crate roots, real `SmolLM2-135M` KV `5/0` |
| 7 | Clean unmodified GGML ASan/LSan/UBSan (`3/3`) | `fa5018e`, `803dbf8` | `PASS` — `native_loader`, `paged_kv`, and `expert_cache` all exit `0` (`0` findings) |
| 8 | Colab T4 `SM75` matrix + recheck + Wave B dense/MoE/plamo2/GELU | `7b1bb91`, `7003a00`, `07936c7` | `PASS` — `33/34 OK`, `1/34 CPU_ONLY_OK`, Wave B `pr33386` dense+MoE, `3.70 CU`, terminated |
| 9 | Canonical registry (`159`), grouping (`61/61`), 35-issue & P2 reconciliation | `f953b45`, `40b4d81`, `a8ac61c`, `c6bb3f1` | `PASS` — `34/64/10/51`, `diff-registry` `19/0/0/0`, `35` issues (`0/9/4/22`), `61` P2 edits (`0` remote ops) |
| 10 | Wave C3 doc sync, Wave C4 `pr33386` readiness & F10v3 audit | `0353a0b`, `3832123` | `PASS` — `compat_docs --check` `3/3`, `D-ABI` labels fixed, `reuse 1149/1149`, `verify_provenance` `1156` |

---

## 2. Independent Final Verification Matrix (`3832123`)

All local builds executed strictly in `/tmp/z10f-f10v3-build` (CPU-only `-j 2`, unmodified `scratch/z66-results/backend-base` `1579b02`, `GGML_INC=.../scratch/llama.cpp-v240/ggml/include`; all `/tmp` build dirs and sanitizer binaries removed after run):

| Gate / Suite | Execution | Result | Measured Output |
| --- | --- | --- | --- |
| C99 ABI header (`include/zwaan_engine.h`) | Live (`3832123`) | `PASS` | `cc -std=c99 -Wall -Wextra -Werror -pedantic -fsyntax-only -x c`: `HEADER_PEDANTIC=OK`, `ABI v1`, `47/47` |
| C99 ABI runtime (`test_zwaan_c99_abi.c`) | Live (`3832123`) | `PASS` | `impl=zwaan_native backend=cpu devices=1`, `EXPORTED_T_ZWAAN=47` |
| `ldd` closure & test-hook scan (`libzwaan_native_*.so` + bench) | Live (`3832123`) | `PASS` | `LDD_CLEAN=OK` (`ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `ZERO_PYTHON`); `NO_TEST_HOOKS_D=OK` |
| `test_zwaan_arch_extra` | Live (`3832123`) | `PASS` | `archs_verified=24 PASS=297 FAIL=0` (`MXFP4 rel_err=3.448e-3/3.435e-3`, `gpt2 f32kv_vs_lut=3.576e-07/2.027e-06`) |
| `test_zwaan_arch_dense_moe_expanded` | Live (`3832123`) | `PASS` | `793 PASS, 0 FAIL (49 arch configs verified)` |
| `test_zwaan_hybrid_e2e` | Live (`3832123`) | `PASS` | `[z10f_hybrid_e2e] pass=429 fail=0` |
| `test_zwaan_arch_hybrid_ssm` | Live (`3832123`) | `PASS` | `[z10f_hybrid_ssm] pass=225 fail=0` |
| `test_zwaan_z4_hybrid` | Live (`3832123`) | `PASS` | `327 PASS, 0 FAIL` (`worst_max_abs=0.000e+00`) |
| `test_zwaan_z4_architectures` | Live (`3832123`) | `PASS` | `143 PASS, 0 FAIL` |
| `test_zwaan_z8_arch_expansion` | Live (`3832123`) | `PASS` | `55 PASS, 0 FAIL` (`[SKIP]` real Gemma4/OLMoE) |
| `test_zwaan_z10f_adaptive_serving` | Live (`3832123`) | `PASS` | `pass=77 fail=0` (`cos_sc_vs_f32=0.99999318`, `mad_avx2=mad_avx512=mad_vnni=mad_avx512_vnni=2.384e-07`) |
| `test_zwaan_z10b_d04_d10` | Live (`3832123`) | `PASS` | `40 PASS, 0 FAIL` (`cos_sc_vs_f32=0.99999340`, `mad=3.576e-07`) |
| `test_zwaan_repack_loader` | Live (`3832123`) | `PASS` | `116 PASS, 0 FAIL` |
| `test_zwaan_repack_rollback` | Live (`3832123`) | `PASS` | `241 PASS, 0 FAIL` |
| `test_zwaan_expert_cache` | Live (`3832123`) | `PASS` | `ALL Z6.2 EXPERT CACHE UNIT & RUNTIME CONCURRENCY TESTS PASSED` (`enq=255 done=255 evict=255 fail=0 parity=0.00e+00 max_eval_ns=270`) |
| `test_zwaan_kv_codec_eval` (synth) | Live (`3832123`) | `PASS` | `pass=24 fail=0` (`bpxor_rle 0.992x`, `q8_0 1.882x`, `q4_0 3.556x`) |
| `test_zwaan_kv_codec_eval --real-kv` (`SmolLM2-135M-Instruct-Q4_0.gguf 16 2`) | Live (`3832123`) | `PASS` | `pass=5 fail=0` (`exact_zero_pct=0.000 rle_max_write_amp=1.0078`, lossless `0.992x`, `q8_0 1.882x cos=0.999970 max_err=6.738e-02`, `q4_0 3.556x cos=0.992400 max_err=1.071e+00`) |
| `zwaan_dense_q40_bench --smoke --threads 2` | Live (`3832123`) | `PASS` | Valid JSON (`zwaan_simd: avx512_vnni`, `repack_available: true`, `k=256,m=256,n=1,8`), `LDD_CLEAN=OK` |
| `test_native_loader_asan` (ASan/LSan/UBSan) | Live (`3832123`) | `PASS` | `ALL test_zwaan_native_loader PASSED` (`fds=6`, `RC_NATIVE_LOADER_ASAN=0`, `0` findings) |
| `test_paged_kv_asan` (ASan/LSan/UBSan) | Live (`3832123`) | `PASS` | `test_zwaan_paged_kv: 302 passed, 0 failed` (`[SKIP]` GPU migration, `RC_PAGED_KV_ASAN=0`, `0` findings) |
| `test_expert_cache_asan` (ASan/LSan/UBSan) | Live (`3832123`) | `PASS` | `RC_EXPERT_CACHE_ASAN=0`, `0` findings (verbatim lines below) |
| `cargo fmt --all -- --check` | Live (`3832123`) | `PASS` | RC=0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | Live (`3832123`) | `PASS` | RC=0 (`--offline`) |
| `cargo test --workspace` | Live (`3832123`) | `PASS` | `220 passed, 0 failed, 8 ignored` (`--offline`, `NO_PROXY=127.0.0.1,localhost`) |
| `python3 -m pytest -q` (full suite) | Live (`3832123`) | `PASS` | `263 passed, 24 skipped, 4 subtests passed in 15.79s`, `POST_PYTEST_STATUS=[]` (`0` leaked files) |
| `generate_compat_docs.py --check` | Live (`3832123`) | `PASS` | `3/3 OK` (`README.md`, `README_TR.md` `--mode readme`; `matrices-and-limitations.md` `--mode full`) |
| `z8_model_matrix_harness.py --diff-registry` | Live (`3832123`) | `PASS` | Baseline `44bf69d672ff2f61a59ad7531be4d0e1068e4d77`; `Matched: 19 | Promoted: 0 | Drifted: 0 | Missing: 0` |
| `verify_provenance.py` | Live (`3832123`) | `PASS` | `7/7 PASS`, `ok=True files_checked=1156 errors=0` |
| `generate_sbom.py --self-test` | Live (`3832123`) | `PASS` | `rust_pkgs=149, py_runtime_deps=0, ggml_rev=1579b0254527, pr33386_sha256=9b1f8482839d, cdx_sha256=3ea0abfe0b65, spdx_sha256=82d3f97c83ab` |
| `uvx reuse lint` | Carried (`#233`) | `CARRIED` | Sandbox `~/.local/share/uv/tools` read-only; `0353a0b`: `1149 / 1149` REUSE 3.3 compliant (`0` errors) |
| `cargo-audit` / `cargo-deny` | Carried (`c6f5e8c`) | `CARRIED` | `0` dep diff since `c6f5e8c`; `cargo-audit 0.22.1` EXIT=0 (`149`/`1691`); `cargo-deny 0.19.0` `bans` false-positive (see §7) |
| `sdist` / `linux_x86_64` wheel / `twine` / `auditwheel` / venv | Carried (`#182`) | `CARRIED` | `c27d79f`: `sdist 774K`, `wheel 14.43 MiB`, `twine` PASS, `auditwheel` `linux_x86_64`, clean venv smoke/uninstall PASS |
| `test_zwaan_expert_cache_tsan` | Carried (`ci.yml`) | `NOT_RUN` | Defined in `.github/workflows/ci.yml:308-313`; not re-run locally in lightweight F10v3 audit |

### Verbatim `test_expert_cache_asan` Output (`3832123`, unmodified `backend-base`, `ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`)

```text
load_backend: loaded CPU backend from /home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/z66-results/backend-base/libggml-cpu-icelake.so
  [ec-runtime-lfu] enq=286 done=286 evict=286 busy=111 null_sync=86 fail=0
  [cpu-split-runtime] parity=0.00e+00 rebuild_fail/release/regrowth/midstep/owner OK
  [SKIP] real ARGETRC v1 traces (set ZWAAN_TRACE_DIR)
  [z10b-01b/32] meta_controller clamps/overrides/dwell/fallback + shadow_scratch OK
  [z10b-05b-d11-boundary] actions=6/6 events=8/8 uma/cg0/frag/timeout/audit=OK max_eval_ns=1097
ALL Z6.2 EXPERT CACHE UNIT & RUNTIME CONCURRENCY TESTS PASSED
RC_EXPERT_CACHE_ASAN=0
```

---

## 3. Canonical Model Registry & Physical vs. Synthetic Coverage

Source: [`docs/architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) (`f953b45`, `159` architectures, `33` primitives, `44` `ggml_type` enums):

- **Overall:** **`34` `VERIFIED_REAL_MODEL`**, **`64` `VERIFIED_SYNTHETIC`**, **`10` `PARTIAL`**, **`51` `UNSUPPORTED`** (`61/61` non-verified entries grouped disjointly in [`z10f-unsupported-partial-grouping.md`](../architecture/z10f-unsupported-partial-grouping.md)).
- **Per-backend (zero inflated `cuda_sm86` claims):**
  - `cpu_x86_64`: **`35`** real, `64` synth, **`9`** partial (`plamo2` downgraded from `VERIFIED_REAL_MODEL` to `PARTIAL`), `51` unsupported.
  - `cuda_sm75` (`COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`): `33` real, `1` synth, `66` impl-unverified, `1` partial (`plamo2`), `58` unsupported.
  - `cuda_sm86` (RTX 3050 Ti, unchanged): `7` real, `12` synth, `80` impl-unverified, `2` partial, `58` unsupported.
  - `metal` / `vulkan` / `rocm`: `101` `HARDWARE_BLOCKED`, `58` `UNSUPPORTED`.
- **Combined 34-checkpoint Colab SM75 matrix (`closure-validation/` + `closure-recheck/`):** **`33/34 OK`** (`18` exact, `15` diff; `31/32` archs GPU+CPU), **`1/34 CPU_ONLY_OK`** (`plamo2`), **`0/34` hard crashes**.
- **CU & teardown (`docs/measurements/z10f-colab-sm75/closure-pr33386-dense-val/cu_accounting.json`):** `session_terminated: true`, `active_assignments: 0`, `usage_rate_hr: 0.0`, Wave B `3818.44 -> 3818.1` (`0.34 CU`, plus `0.18 CU` delayed settle from `3818.62`), cumulative F1 delta **`3.70 CU`** (`3821.8 -> 3818.1`).
- **Still Synthetic-Only / Hardware-Blocked:** `64` synthetic-only archs, `zwaan_mgpu_*`, `zwaan_core::distributed`, `Q4_0` KV (`EXPERIMENTAL`, `PPL 774.173`), local RTX 3050 Ti post-cooling re-check, `L4`/`A100`/`H100`/Blackwell, physical multi-GPU, physical Apple Silicon/Metal (`#71`), ROCm, discrete Vulkan, ARM64, Windows post-`beta.2`, Win32 FerrousLLM (`#72`), and `>=48 GiB` RAM `qwen4exp pp>2048` (`#28`).

---

## 4. Matched Diagnoses & Wave B `D-04` Performance (`COLAB_INDEPENDENT_HW` T4 `SM75`)

- **Dense CPU `Q4_0` Check 1A (`zwaan_dense_q40_bench`, `closure-pr33386-dense-val/REPORT.md`):** `4096×4864 N=32`: `ZwaanBlockQ4_0x8` **`493.87`** vs `pr33386` `323.28 GF` (**`1.53×`**, range `1.53–1.75×` on largest shapes); `unmod` **`328.37`** vs `196.81 GF` (**`1.67×`**, range `1.67–1.92×`).
- **Real Dense CPU `Q4_0` Check 1B (`ngl=0`):** `qwen2_q40` (`126b3d8cc5aef10e`), `gemma3_q40` (`29e1aac561e5fc60`), `qwen35_q40` (`1086d7aee46a8445`) 100% bit-exact across `unmod_off`/`unmod_repack`/`pr33386_repack`; E2E `pr33386` vs `unmod_repack` within noise (`-3.3%..+3.7% pp`, `-0.3%..+2.5% dec`).
- **Unmodified GGML `1579b02` MoE Check 2:** `olmoe_q40` `no_ec` `134.59/49.62` (`+68.0%/+48.6%`), `ec256` `132.46/57.41` (`+63.3%/+23.9%`, `swap_d=0.0`, **`Exact off==nat: False`**, see §7 nit); `olmoe_q4km` `no_ec` `107.40/42.18` (`+47.4%/+9.8%`), `ec256` `107.37/41.79` (`+39.5%/+10.3%`, bit-exact `77e4d280e5e8412f`, `swap_d=0.0`).
- **Prior Part C (`closure-validation/` / `closure-recheck/`):** `olmoe_q40` `ZwaanBlockQ4_0x8` `+17.4–21.8% dec` vs `pr33386` (step-1 near-tie `+0.0301`); `olmoe_q4km` `ZwaanBlockQ4_Kx8` `no_ec` `104.89/42.14`, `ec256` `108.18/42.43` (`77e4d280e5e8412f`).
- **`pr33386` status:** **`INTERIM_RETAINED`** (`REMOVAL_CANDIDATE` across both MoE and dense CPU `Q4_0`/`Q4_K`; all technical preconditions met, pending owner approval).
- **`plamo2` Check 3 (`17301f1`):** Still `CPU_ONLY_OK` — GPU `rc=1` (`non-finite logits encountered during greedy sampling`), CPU `25.05/15.74` (`sha16=90b44c0fdcab6576`, `gen_tokens=[0]*16`). `RopeMode::Neox` fix (`44bf69d`) landed afterward (synthetic `429/0`; real re-check pending).
- **`gpt2` Pure-GGML GELU Probe Check 4 (`gpt2_gelu_probe.json`):** `max_abs_cpu_vs_cuda=9.665489e-04`, `cpu_vs_tanh_ref=9.666445e-04` (FP16 LUT), `cuda_vs_tanh_ref=5.045401e-06` (F32 `tanhf`). Prior `f16` KV == `f32` KV identically.

---

## 5. Issue Matrix & Project #2 Reconciliation (`0` Remote Mutations)

Sources: [`z10f-issue-evidence-matrix.{md,json}`](z10f-issue-evidence-matrix.md) & [`z10f-project2-reconciliation.{md,json}`](z10f-project2-reconciliation.md) (`a8ac61c`):

- **`35` open issues (`0` open PRs):** `VERIFIED_RESOLVED: 0`, `DUPLICATE: 0`, `OBSOLETE: 0`, **`APPROVAL_BLOCKED: 9`**, **`HARDWARE_BLOCKED: 4`**, **`UNRESOLVED: 22`** (all `22` individually reconciled with 4-bucket breakdowns). Owner AC-by-AC closure candidates: **`#60`** (strongest), **`#32`** (real `SmolLM2-135M` KV `5/0` added), **`#61`**, **`#39`** (`#32` stays `UNRESOLVED` pending owner decision).
- **Project #2 (`Zwaan Development`):** `61` deterministic read-only proposed changes, **`0` open -> `Done` promotions**, **`0` remote mutations**.

---

## 6. Owner ABI & Subsystem Decision Packet (`Z11+`)

Canonical source: [`docs/architecture/z10f-subsystem-abi-escalations.md`](../architecture/z10f-subsystem-abi-escalations.md) (`L110-121`; zero ABI v1 changes made; owner-selectable `Pre-v0.1.0` / `v0.2.0 additive minor` / `Deferred` — NOT auto-deferred):

- **`D-ABI-1`:** Bidirectional encoders, embeddings & rerankers (additive `zwaan_encode_*`/`zwaan_embedding_*`).
- **`D-ABI-2`:** Multimodal vision/audio/OCR & `mmproj` (`16` `UNSUPPORTED`; sidecar `include/zwaan_mm.h`, no `libmtmd`).
- **`D-ABI-3`:** Encoder-decoder split graph (`t5`, additive `zwaan_encdec_*`).
- **`D-SUB-4`:** Looped, speculative/draft (`eagle3` sidecar-only ref), diffusion, linear-hybrid & BitNet CUDA `I2_S`.

Both [`docs/guides/matrices-and-limitations.md:314`](../guides/matrices-and-limitations.md#L314) and [`docs/releases/v0.1.0-draft.md:66`](../releases/v0.1.0-draft.md#L66) now match these canonical labels verbatim and cross-link [`z10f-unsupported-partial-grouping.md`](../architecture/z10f-unsupported-partial-grouping.md) (`10 + 51 = 61`).

---

## 7. File-Size Census, Fixed F10v2 Items & Remaining Notes

- **Whole-repo line-count scan (`3832123`, `1156` tracked files, `662` code/doc files):** **`0` code/doc files `>=1000L`**, `62` at `800–999L` (top: `serving_ext.rs` `984L`, `z8_model_matrix_harness.py` `982L`, `controller.rs` `979L`, `policy.rs` `976L`, `placement.rs` `976L`). Non-code: **`40` raw measurement `*.json >=1000L`** (incl. `closure-recheck/real_models_result.json` `1498L`, `closure-pr33386-dense-val/wave_b_result.json` `1161L`), **`2` archive/lock files** (`integrations/llama.cpp/argus.patch` `5639L`, `rust/Cargo.lock` `1466L`), plus `2` binary PNG assets (`assets/branding/zwaan.png`, `org-profile-zwaan-labs/assets/branding/zwaan.png`).
- **Frozen / historical integrity:** `pyproject.toml` (`0.1.0b5`), `rust/Cargo.toml` (`0.1.0-beta.5`), `CHANGELOG.md`, `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (`SHA-256 9b1f8482839d0d8ec8a4fde5467b59a4d9e6818dd2c781d7bf3937d08be94fdb`), and historical `docs/measurements/{z10b-validation,z8-validation-report,z9-validation}/` verified untouched.
- **F10v2 items verified FIXED at `3832123`:**
  - `docs/guides/matrices-and-limitations.md:314` & `docs/releases/v0.1.0-draft.md:66` `D-ABI-1..3` / `D-SUB-4` labels aligned with canonical escalation doc (not auto-deferred).
  - `docs/security/z10f-security-licensing-audit.md` L23, L26, L95 all read **`1149 / 1149`**.
  - `docs/plans/z10f-repo-debt-audit.md:50` reads **`11` workflow + `1` script apply lines**.
  - `engine/src/zwaan_qwen2_layer_major.cpp` scalar `arch.n_head` sites resolved to `arch.head_at(il)` (`9b03439`).
  - `pytest` 3-file leak fixed (`803dbf8`; `POST_PYTEST_STATUS=[]`).
- **Remaining non-blocking notes:**
  1. **Wave C4 precision nit (`#235`):** `docs/plans/z10f-pr33386-removal-plan.md` marks `MoE Q4_0 native replacement` `MET` under a `"bit-exactly"` requirement without noting `olmoe_q40` `Exact off==nat: False` (`41d43009a7052924`/`cc1cc4c15e4c6907`/`e086efd3d7cec779`, prior step-1 near-tie `+0.0301`); only `olmoe_q4km` (`77e4d280e5e8412f`) is bit-exact.
  2. `plamo2` GPU non-finite logits fail-closed + CPU `[0]*16` (`90b44c0fdcab6576`, `cpu_x86_64: PARTIAL`); post-NeoX (`44bf69d`) real-checkpoint re-check still pending for `plamo2`/`falcon-h1`/`lfm2`.
  3. `cargo-deny 0.19.0` flags path-only workspace dep `zwaan-core.workspace = true` under `bans` (false-positive; `cargo-audit 0.22.1` EXIT=0).
  4. Owner-gated release hygiene: `0/32` signed Git tags, unpinned `rustup`/Windows CUDA installer URLs, `actions/attest-build-provenance` on Win/macOS workflows, `n_tensor_overrides`/`adaptive_mtp` fail-closed, `DEFAULT_KV_CACHE_TYPE="q4_0"` schema-v3 (`#68`), and `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT` (`#43`).
