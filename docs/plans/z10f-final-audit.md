# Zwaan Inference Z10-Final — Independent Final Audit v2 (F10)

- **Auditor:** `verifier` (read-only independent gatekeeper; zero product source edits)
- **Branch / Evaluated Commit:** `sprint/z10f-verify` / `sprint/z10f-integrated` @ `a274ea43caecb28b2a4e7e01bc7402c4e5aba1cb`
- **History / Linearity:** `48` linear Conventional Commits over `e5c3b3f` (`78` over `origin/main` `b9894d9c`), `0` merges (`MERGES_E5=0`, `MERGES_B9=0`), `0` `Co-Authored-By` / `Generated-By` AI attribution trailers *(single regex hit on `openai-moe` model arch id in `e5f3f81`)*
- **Frozen Product Versions (untouched):** Python `0.1.0b5` (`dependencies = []`), Rust `0.1.0-beta.5`, `CHANGELOG.md` release headers untouched
- **C99 Public ABI:** `ZWAAN_ENGINE_ABI_VERSION = 1u`, `47/47` frozen `ZWAAN_API` / `T zwaan_*` exports, `HEADER_PEDANTIC=OK`, `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `ZERO_PYTHON`, `NO_TEST_HOOKS_D=OK`
- **Execution Mode:** Lightweight CPU-only verification (`-j 2`, local heavy GPU/CPU benchmarking suspended pending cooling maintenance) + independent Colab Tesla T4 (`SM75`) artifacts (`COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`)

## Verdict: **`CONDITIONAL GO`**

**Owner-gated `v0.1.0` release-candidate preparation is `CONDITIONAL GO`** strictly inside the verified stable envelope (`Linux x86_64 CPU`, tested NVIDIA `SM86` baseline + independent Colab `SM75`, `F16` KV default, all experimental levers OFF by default: `Q4_0` KV, `ZWAAN_CPU_REPACK`, `ZWAAN_PLE_CONT`, `meta_controller_enabled`, `shadow_scratch_slots`). Zero P0 correctness, memory-safety, security, C ABI, or release-integrity regressions were detected at `a274ea4`.

**Explicit `NO-GO` Boundaries:** Do NOT auto-tag/publish `v0.1.0`, remove `pr33386` without owner approval (now `REMOVAL_CANDIDATE` for all MoE `Q4_0`/`Q4_K`), claim `plamo2` GPU support (`CPU_ONLY_OK`), merge Colab `SM75` figures into RTX 3050 Ti `SM86`, or promote synthetic-only/experimental/blocked surfaces to stable.

**Mandatory Conditions Before Tagging/Publishing `v0.1.0`:**
1. Lead Maintainer approval for version bump (`0.1.0`), `CHANGELOG.md`, signed tag (`git tag -s v0.1.0`), split ruleset `29885886`, and `pr33386` disposition.
2. Release-time multi-platform CI builds: green `manylinux_2_28_x86_64` wheel (`Dockerfile.manylinux-cuda128` draft `#50`), `release-windows.yml`, `release-macos.yml`, `SHA256SUMS`, deterministic CycloneDX/SPDX SBOM attachments, and `actions/attest-build-provenance`.
3. Legal/policy clearance (`IP-01..IP-09`, incl. CUDA 12.8 `cudart` audit) and explicit owner decision on `D-ABI-1..3`, `D-SUB-4`, and `ARGUS`/legacy retirement (`#43`, `#68`).
4. Release-note disclosure of `plamo2` GPU fail-closed status (`CPU_ONLY_OK`), `gpt2` CPU/GPU divergence (`GGML_GELU_FP16` LUT vs CUDA `tanhf` F32), `C5` `olmoe_q40_moecpu_d04_vs_base` near-tie (`+0.0301`), and RTX 3050 Ti post-cooling re-verification.

---

## 1. Ten Closure-Wave Deliverables (`e5c3b3f -> a274ea4`)

| # | Deliverable | Integrated SHA(s) | Status & Evidence |
| --- | --- | --- | --- |
| 1 | CI/Docker/REUSE/packaging parity (`windows-ci`, `cuda-sharded-build`, PEP 503, Risk 2, `#60` coverage) | `9e5c69e`, `90dd94a`, `1f01bf4` | `PASS` — non-root `USER zwaan`, `.dockerignore`, root `LICENSES/`, `pr_policy_check.py`, `generate_pep503_index.py` |
| 2 | Wave-2 dense/MoE/MLA expansion (`+24` archs, `kimi-k2` pretok, `MXFP4` fail-closed) | `a1f804a`, `98d13c5` | `PASS` — `test_zwaan_arch_extra` `24 archs, 297/0`, `test_zwaan_arch_dense_moe_expanded` `793/0` |
| 3 | Hybrid/SSM/RWKV/BitNet E2E + real HF norm fixes (`falcon-h1`, `plamo2`, `rwkv6`/`7`) | `51b5126`, `61be727`, `7f0a552` | `PASS` — `test_zwaan_hybrid_e2e` `393/0`, `test_zwaan_arch_hybrid_ssm` `225/0`, `test_zwaan_z4_hybrid` `327/0` |
| 4 | `openelm` per-layer query-head crash fix + `gpt2` parity audit | `f2bc25d` | `PASS` — `probe_hd` uses `arch.head_at(il)` + `nh % hkv != 0` guard; `gpt2` matches `gpt2.cpp` op-for-op |
| 5 | `ZwaanBlockQ4_Kx8` native repack + pre-decoded scale / 2-tile AVX-512 / overflow & ISA guards | `5031112`, `0454c16`, `53677cf` | `PASS` — `test_zwaan_z10f_adaptive_serving` `77/0` (`cos=0.99999318`, `mad=2.384e-07` on AVX2/AVX-512/VNNI) |
| 6 | Rust `unsafe` `// SAFETY:` + `#![deny(clippy::undocumented_unsafe_blocks)]` + serving/KV closures | `5031112`, `eab2490` | `PASS` — `124` `// SAFETY:` lines (`114`+`9` blocks/impls), `#![deny]` on all 4 crate roots, `kv_codec_eval` `24/0` |
| 7 | `nightly.yml` ASan/UBSan fix + `ci.yml` `EC_PROD_SRCS` + `Dockerfile.manylinux-cuda128` draft | `fa5018e` | `PASS` — `test_native_loader_asan` (`fds=6`) & `test_paged_kv_asan` (`302/0`) clean under ASan/LSan/UBSan |
| 8 | Colab Tesla T4 `SM75` closure validation + targeted recheck (`34` real HF checkpoints) | `7b1bb91`, `600500b`, `ffc6eef`, `7003a00` | `PASS` — `33/34 OK` (`31/32` archs GPU+CPU), `1/34 CPU_ONLY_OK` (`plamo2`), `0/34` crashes, `3.18 CU`, terminated |
| 9 | Canonical registry (`159`), `--diff-registry`, `z8` test refresh, 35-issue matrix, Project #2 plan | `718613f`, `75af2aa`, `65af057`, `c26e9fa` | `PASS` — `34/64/10/51`, `diff-registry` `19/0/0/0`, `z8` `55/0`, `35` issues (`0/9/4/22`), `61` P2 edits (`0` remote ops) |
| 10 | Doc sync (`generate_compat_docs.py`), Step 3D REUSE/SBOM/wheel/pytest & F10v2 audit | `c27d79f`, `a274ea4` | `PASS` — `compat_docs --check` `3/3`, `verify_provenance.py` `7/7` (`1136` files), `pytest` `262/24` |

---

## 2. Independent Final Verification Matrix (`a274ea4`)

All local builds executed strictly in `/tmp/z10f-f10v2-build` (CPU-only `-j 2`, unmodified `ggml-base`/`ggml-cpu` `1579b02`, temp dirs removed after run):

| Gate / Suite | Execution | Result | Measured Output |
| --- | --- | --- | --- |
| C99 ABI header (`include/zwaan_engine.h`) | Live (`a274ea4`) | `PASS` | `cc -std=c99 -Wall -Wextra -Werror -pedantic -fsyntax-only`: `HEADER_PEDANTIC=OK`, `ABI v1`, `47/47` |
| C99 ABI runtime (`test_zwaan_c99_abi.c`) | Live (`a274ea4`) | `PASS` | `impl=zwaan_native backend=cpu devices=1`, `EXPORTED_T_ZWAAN=47` *(POSIX `dlsym` cast warns under `-pedantic`)* |
| `ldd` closure & test-hook scan (`libzwaan_native_*.so`) | Live (`a274ea4`) | `PASS` | `LDD_CLEAN=OK` (`ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `ZERO_PYTHON`); `NO_TEST_HOOKS_D=OK` |
| `test_zwaan_arch_extra` | Live (`a274ea4`) | `PASS` | `archs_verified=24 PASS=297 FAIL=0` (`MXFP4 rel_err=3.45e-3/3.43e-3`, `gpt2 f32kv_vs_lut=3.576e-07/2.027e-06`) |
| `test_zwaan_arch_dense_moe_expanded` | Live (`a274ea4`) | `PASS` | `793 PASS, 0 FAIL (49 arch configs verified)` |
| `test_zwaan_hybrid_e2e` | Live (`a274ea4`) | `PASS` | `pass=393 fail=0` |
| `test_zwaan_arch_hybrid_ssm` | Live (`a274ea4`) | `PASS` | `pass=225 fail=0` |
| `test_zwaan_z4_hybrid` | Live (`a274ea4`) | `PASS` | `327 PASS, 0 FAIL` (`worst_max_abs=0.000e+00`, `[SKIP]` real Qwen4) |
| `test_zwaan_z4_architectures` | Live (`a274ea4`) | `PASS` | `143 PASS, 0 FAIL` |
| `test_zwaan_z8_arch_expansion` | Live (`a274ea4`) | `PASS` | `55 PASS, 0 FAIL` (`[SKIP]` real Gemma4/OLMoE) |
| `test_zwaan_z10f_adaptive_serving` | Live (`a274ea4`) | `PASS` | `pass=77 fail=0` (`cos_sc_vs_f32=0.99999318`, `mad_avx2=mad_avx512=mad_vnni=2.384e-07`) |
| `test_zwaan_z10b_d04_d10` | Live (`a274ea4`) | `PASS` | `40 PASS, 0 FAIL` |
| `test_zwaan_repack_loader` | Live (`a274ea4`) | `PASS` | `116 PASS, 0 FAIL` |
| `test_zwaan_repack_rollback` | Live (`a274ea4`) | `PASS` | `241 PASS, 0 FAIL` |
| `test_zwaan_expert_cache` | Live (`a274ea4`) | `PASS` | `ALL Z6.2 EXPERT CACHE UNIT & RUNTIME CONCURRENCY TESTS PASSED` (`max_eval_ns=252`) |
| `test_zwaan_kv_codec_eval` | Live (`a274ea4`) | `PASS` | `pass=24 fail=0` |
| `test_native_loader_asan` (ASan/LSan/UBSan) | Live (`a274ea4`) | `PASS` | `ALL test_zwaan_native_loader PASSED` (`fds=6`, zero sanitizer findings) |
| `test_paged_kv_asan` (ASan/LSan/UBSan) | Live (`a274ea4`) | `PASS` | `302 passed, 0 failed` (`[SKIP]` GPU migration, zero sanitizer findings) |
| `cargo fmt --all -- --check` | Live (`a274ea4`) | `PASS` | `CARGO_FMT=OK` |
| `cargo clippy --workspace --all-targets -- -D warnings` | Live (`a274ea4`) | `PASS` | RC=0 (`23.57s`, `--offline -j 2`) |
| `cargo test --workspace` | Live (`a274ea4`) | `PASS` | `220 passed, 0 failed, 8 ignored` (`NO_PROXY=127.0.0.1,localhost`) |
| `python3 -m pytest -q` (full suite) | Live (`a274ea4`) | `PASS` | `262 passed, 24 skipped, 4 subtests passed in 16.14s` *(cleaned 3 leaked files)* |
| `generate_compat_docs.py --check` | Live (`a274ea4`) | `PASS` | `3/3 OK` (`README.md`, `README_TR.md` readme; `matrices-and-limitations.md` full) |
| `z8_model_matrix_harness.py --diff-registry` | Live (`a274ea4`) | `PASS` | `Matched: 19 | Promoted: 0 | Drifted: 0 | Missing: 0` |
| `verify_provenance.py` | Live (`a274ea4`) | `PASS` | `7/7 PASS`, `files_checked=1136, errors=0` |
| `generate_sbom.py --self-test` | Live (`a274ea4`) | `PASS` | `rust_pkgs=149, py_runtime_deps=0, ggml_rev=1579b0254527, pr33386_sha256=9b1f8482839d` (`cdx=be46697e1825`, `spdx=6198cb56f263`) |
| `uvx reuse lint` | Carried (`#182`) | `CARRIED` | Sandbox `~/.local/share/uv/tools` read-only; `c27d79f`: `1129/1129` REUSE 3.3 compliant (`0` non-report diffs since) |
| `cargo-audit` / `cargo-deny` | Carried (`c6f5e8c`) | `CARRIED` | `0` diff `c6f5e8c..a274ea4` on `Cargo.{toml,lock}`/`deny.toml`; `cargo-audit 0.22.1` EXIT=0 (`149`/`1691`); `cargo-deny 0.19.0` false-positive (see §7) |
| `sdist` / `linux_x86_64` wheel / `twine` / `auditwheel` / venv | Carried (`#182`) | `CARRIED` | `c27d79f`: `sdist 774K` (`abb0a100...`), `wheel 14.43 MiB` (`8b89e5f6...`), `twine` PASS, `auditwheel` `linux_x86_64`, clean venv smoke/uninstall PASS |

---

## 3. Canonical Model Registry & Physical vs. Synthetic Coverage

Source: [`docs/architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) (`75af2aa`, `260L`, `159` architectures, `33` primitives, `44` `ggml_type` enums):

- **Overall:** **`34` `VERIFIED_REAL_MODEL`**, **`64` `VERIFIED_SYNTHETIC`**, **`10` `PARTIAL`**, **`51` `UNSUPPORTED`** (`0` `IMPLEMENTED_UNVERIFIED`/`HARDWARE_BLOCKED`/`ACCESS_BLOCKED` top-level).
- **Per-backend (zero inflated `cuda_sm86` claims):**
  - `cpu_x86_64`: `36` real (`33` SM75+CPU + `gemma4-dense`, `gemma4-moe`, `plamo2`), `64` synth, `8` partial, `51` unsupported.
  - `cuda_sm75` (`COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`): `33` real (`31` Colab OK `gguf_arch`s + pre-existing `llama`, `qwen3`), `1` synth, `66` impl-unverified, `1` partial (`plamo2`), `58` unsupported.
  - `cuda_sm86` (RTX 3050 Ti, unchanged): `7` real (`gemma3`, `gemma4-dense`, `llama`, `olmoe`, `qwen2`, `qwen3`, `qwen35`), `12` synth, `80` impl-unverified, `2` partial, `58` unsupported.
  - `metal`/`vulkan`/`rocm`: `101` `HARDWARE_BLOCKED`, `58` `UNSUPPORTED`.
- **Combined 34-checkpoint Colab SM75 matrix (`closure-validation/` + `closure-recheck/`):** **`33/34 OK`** (`18` exact GPU==CPU, `15` diff; `openelm`, `falcon_h1`, `rwkv6`, `rwkv7` flipped `FAIL -> OK`), **`1/34 CPU_ONLY_OK`** (`plamo2` GPU `rc=1` clean fail-closed: `non-finite logits encountered during greedy sampling`), **`0/34` hard crashes**. `bitnet` HF checkpoint excluded (`I2_S`-only, absent in GGML `1579b02`).
- **CU & teardown (`closure-recheck/cu_accounting.json`):** `session_terminated: true`, `active_assignments: 0`, `usage_rate_hr: 0.0`, balance `3818.86 -> 3818.62` (`0.24 CU` recheck; cumulative F1 delta **`3.18 CU`** from `3821.80`).
- **Still Synthetic-Only / Hardware-Blocked:** `64` synthetic-only archs, `zwaan_mgpu_*` (`125/0`), `zwaan_core::distributed`, `Q4_0` KV (`EXPERIMENTAL`, `PPL 774.173`), local RTX 3050 Ti post-cooling Stage 4 re-check, `L4`/`A100`/`H100`/Blackwell, physical multi-GPU, physical Apple Silicon/Metal (`#71`), ROCm, discrete Vulkan, ARM64, Windows post-`beta.2`, Win32 FerrousLLM (`#72`), and `>=48 GiB` RAM `qwen4exp pp>2048` (`#28`).

---

## 4. Matched Diagnoses & `D-04` Performance (`COLAB_INDEPENDENT_HW` T4 `SM75`)

- **Part B — `olmoe_q40` Step-1 Flip (`--dump-logits-topk 5`):** Confirmed expected near-tie, **NOT** a `ZwaanBlockQ4_0x8` bug. Step 0 agrees across all 4 arms (`272`, `+0.545–0.560`); step 1 separates `85` vs `61` by only **`+0.0301`** logits in `no_ec_off`, flipping to identical `fcf47d8ec4d3e77c` in `no_ec_native`, `ec256_off`, and `ec256_native`.
- **`gpt2` Step-0 Diagnosis (`--dump-logits-topk 5`):** `f16` KV == `f32` KV **identically** on both GPU (`374f05e2a338edd4`, `s0` `69: -69.6161`, `11: -69.8933`) and CPU (`35b84b9d051c4850`, `s0` `11: -69.8919`, `262: -70.0023`, `287: -70.5812`). Token `11` shifts `0.0014` while token `69` shifts **`>= 0.9651`** logits — consistent with upstream `ggml/src/ggml-cpu/vec.h:46,1029-1043` (`#define GGML_GELU_FP16` LUT) vs `ggml-cuda/unary.cuh:102-107` (`tanhf` F32) compounding across 12 `Q4_K_M` layers.
- **Part C — `D-04` Native Repacked Kernels (`olmoe_q40` & `olmoe_q4km`, `avx512vnni=false` on Colab Xeon; VNNI verified locally):**
  - `olmoe_q40` (`ZwaanBlockQ4_0x8`, `closure-validation/`): `no_ec` `48.64 dec / 130.40 pp` vs `pr33386` `41.44 / 95.24` (`+17.4% dec`); `ec256` `55.04 dec` vs `pr33386` `45.18` (`+21.8% dec`).
  - `olmoe_q4km` (`ZwaanBlockQ4_Kx8`, `closure-recheck/`, `q4k=40`, `skip=none`, `swap_d=0.0`, ALL arms bit-exact **`77e4d280e5e8412f`**):
    - `no_ec`: `native` **`104.89 pp / 42.14 dec`** (`+65.2% / +32.4%` vs prior native; beats `ggml_repack` `97.58/39.26`, `off` `74.79/40.04`, prior `pr33386` `93.14/34.06`).
    - `ec256`: `native` **`108.18 pp / 42.43 dec`** (`+67.7% / +40.6%` vs prior native; beats `ggml_repack` `88.59/38.66`, `off` `74.73/40.44`, prior `pr33386` `91.41/33.33`).
  - **`pr33386` status:** **`INTERIM_RETAINED`** (`REMOVAL_CANDIDATE` for all MoE `Q4_0`/`Q4_K`; pending owner approval / dense CPU `Q4_0` check).

---

## 5. Issue Matrix & Project #2 Reconciliation (`0` Remote Mutations)

Sources: [`z10f-issue-evidence-matrix.{md,json}`](z10f-issue-evidence-matrix.md) & [`z10f-project2-reconciliation.{md,json}`](z10f-project2-reconciliation.md) (`c26e9fa`, verified `0` mismatches, all cited SHAs verified ancestors, `0` fabricated closures):

- **`35` open issues (`0` open PRs):** `VERIFIED_RESOLVED: 0`, `DUPLICATE: 0`, `OBSOLETE: 0`, **`APPROVAL_BLOCKED: 9`** (`#18, #31, #35, #36, #41, #43, #49, #50, #68`), **`HARDWARE_BLOCKED: 4`** (`#28, #42, #71, #72`), **`UNRESOLVED: 22`** (`#26, #27, #29, #30, #32–#34, #37–#39, #44, #45, #51–#55, #59–#61, #69, #96`). Owner closure candidates: `#60` (strongest), `#32`, `#61`, `#39`.
- **Project #2 (`Zwaan Development`):** `61` deterministic read-only field updates (`Status: 23`, `Target Release: 13`, `Hardware Required: 13`, `Priority: 7`, `Area: 5`), **`0` open -> `Done` transitions**, **`0` remote mutations**.

---

## 6. Owner ABI & Subsystem Decision Packet (`Z11+`)

Canonical source: [`docs/architecture/z10f-subsystem-abi-escalations.md`](../architecture/z10f-subsystem-abi-escalations.md) (`L111-114`, zero ABI v1 changes made):

- **`D-ABI-1` (Encoders / Embeddings / Rerankers):** `bert`, `modern-bert`, `nomic-bert`, `jina-bert-v2`, `gritlm` (`PARTIAL`); `nomic-bert-moe`, `jina-bert-v3`, `neo-bert`, `eurobert`, `gemma-embedding*`, `llama-embed`, `pangu-embedded`, `t5encoder` (`UNSUPPORTED`). Needs additive embedding/pooling ABI.
- **`D-ABI-2` (Multimodal Vision / Audio / OCR & `mmproj`):** `16` families (all `UNSUPPORTED`). Needs separate `include/zwaan_mm.h` sidecar ABI (no `libmtmd`).
- **`D-ABI-3` (Encoder-Decoder Split Graph):** `t5` (`UNSUPPORTED`). Needs dual encoder+decoder cross-KV API.
- **`D-SUB-4` (Looped, Speculative, Diffusion, Linear-Hybrid & Ternary GPU):** `kimi-linear` (`PARTIAL`), `kimi-k3*`/`lfm3`/`minimax-01/m1`/`inkling2*`/`gemma4-assistant`/`eagle3`/`dream`/`llada*`/`rnd1` (`UNSUPPORTED`), `bitnet` CUDA/`I2_S`/`#37` (`PARTIAL`). Keep fail-closed pending real GGUFs / substrate decisions.

---

## 7. File-Size Census, Minor Notes & Remaining Debt

- **Whole-repo scan (`725` code/doc files at `a274ea4`):** **`0` files `>=1000L`**, `65` at `800–999L` (top: `serving_ext.rs` `984L`, `z8_model_matrix_harness.py` `982L`, `controller.rs` `979L`, `policy.rs` `976L`, `placement.rs` `976L`). `39` raw `*.json` files `>=1000L` (non-code data, incl. `closure-recheck/real_models_result.json` `1498L`).
- **Frozen / historical integrity:** `pyproject.toml`, `rust/Cargo.{toml,lock}`, `CHANGELOG.md`, `include/zwaan_engine.h`, `integrations/llama.cpp/argus.patch`, and all prior `docs/measurements/**` dirs verified untouched.
- **Minor / Out-of-Scope Notes (non-blocking for `CONDITIONAL GO`):**
  1. `engine/src/zwaan_qwen2_layer_major.cpp:414,424,461` still reads scalar `arch.n_head` (unreachable for dense `openelm`; gated on `moe_streamer_`).
  2. `plamo2` GPU fails closed on non-finite logits (`CPU_ONLY_OK` on `mmnga/plamo-2-1b-gguf` SM75 `7003a00`).
  3. `gpt2` CPU/GPU divergence matches upstream `ggml-cpu/vec.h:46` `GGML_GELU_FP16` LUT vs CUDA `tanhf` F32 (not confirmed against `llama-cli` yet).
  4. `cargo-deny 0.19.0` flags path-only workspace dep `zwaan-core.workspace = true` under `bans` (false-positive; `cargo-audit 0.22.1` EXIT=0).
  5. `docs/security/z10f-security-licensing-audit.md:26` cites historical `1091/1091` on the `Root LICENSES/` row (row 23 is `1129 / 1129`).
  6. Full `pytest` leaves 3 untracked 14-byte files (`s1`, `sessions`, `usage`) in repo root (cleaned after audit run).
  7. `docs/measurements/z10f-colab-sm75/closure-recheck/real_models_result.json` (`1498L`) is immutable raw measurement JSON (non-code).
  8. **Summary-doc label drift caught in F10v2:** `docs/guides/matrices-and-limitations.md:314` and `docs/releases/v0.1.0-draft.md:66` summarize `D-ABI-1..3` as `(isolation_domain HTTP prefix reuse, async DMA migrate, persistent KV manifest)` and `D-SUB-4` as `(multimodal/encoder-decoder)` — inconsistent with canonical `docs/architecture/z10f-subsystem-abi-escalations.md:111-114` (§6 above); align before publishing `v0.1.0`.
  9. **Owner-gated release hygiene:** `0/32` signed Git tags, unpinned `rustup`/Windows CUDA installer URLs, `actions/attest-build-provenance` on Win/macOS workflows, `n_tensor_overrides`/`adaptive_mtp` fail-closed (`zwaan_native_abi_lifecycle.cpp:348,530`), `DEFAULT_KV_CACHE_TYPE="q4_0"` schema-v3 (`#68`), and `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT` (`#43`).
