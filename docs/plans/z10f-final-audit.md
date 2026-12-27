# Zwaan Inference Z10-Final — Independent Final Audit (F10)

- **Auditor:** `verifier` (read-only independent gatekeeper; zero edits to product source code)
- **Branch / Evaluated Commit:** `sprint/z10f-verify` / `sprint/z10f-integrated` @ `bd39249c7ea02528292746683638bb1ab802f3f7`
- **Base Commit:** `e5c3b3f97e4716f85dccf45314a1054b13dc6be1` (`24` linear Conventional Commits, `0` merges, `0` `Co-Authored-By` / AI attribution trailers)
- **Origin/Main Baseline:** `b9894d9c72d5bb536492a3b91015d87205f4bf1c`
- **Product Versions (untouched):** Python `0.1.0b5` (`dependencies = []`), Rust `0.1.0-beta.5`
- **C99 Public ABI:** `ZWAAN_ENGINE_ABI_VERSION = 1u`, `47/47` frozen `ZWAAN_API` / `T zwaan_*` exports, `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `ZERO_PYTHON`
- **Execution Mode:** Lightweight CPU-only verification (`-j 2`, local heavy GPU/CPU benchmarking suspended pending cooling maintenance) + independent Colab Tesla T4 (`SM75`) artifacts (`is_rtx_3050_ti: false`)

## Verdict: **`CONDITIONAL GO`**

**Release-candidate preparation (`v0.1.0` owner-gated review) is `CONDITIONAL GO`** strictly within the verified stable envelope (`Linux x86_64 CPU`, tested NVIDIA `SM86` baseline + independent Colab `SM75`, `F16` KV default, all experimental levers OFF by default). **Do NOT auto-tag, auto-publish, remove `pr33386`, or promote synthetic-only/experimental/blocked surfaces to stable.** Zero P0 correctness, security, C ABI, or release-integrity regressions were detected at `bd39249`.

**Mandatory Conditions Before Tagging/Publishing `v0.1.0`:**
1. Lead Maintainer approval for version bump (`0.1.0`), `CHANGELOG.md`, signed tag (`git tag -s v0.1.0`), and split ruleset `29885886`.
2. Release-time CI artifacts: green `manylinux_2_28_x86_64` wheel build, `release-windows.yml`, `release-macos.yml`, `SHA256SUMS`, `CycloneDX`/`SPDX` SBOM attachments, and `actions/attest-build-provenance` across all platforms.
3. Legal/policy review of `IP-01..IP-09` (including CUDA 12.8 `cudart` audit) and explicit acceptance of `ggml-cpu-q40-repack-pr33386.patch` remaining `INTERIM_RETAINED`.
4. Explicit disclosure in release notes that `C5` `olmoe_q40_moecpu_d04_vs_base` returned `REJECT` (`token_parity_exact=False` vs `off`, matching `ec256_off`/`ec256_native`) and that RTX 3050 Ti local post-`bd39249` thermal/Stage 4 re-checks await cooling maintenance.

---

## 1. Issue-to-Evidence Matrix Summary

Canonical sources: [`docs/plans/z10f-issue-evidence-matrix.md`](z10f-issue-evidence-matrix.md) and [`docs/plans/z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json) (`ba33535`, verified `35/35` exact JSON<->MD ID and status parity, `0` mismatches, `0` fabricated closures, `0` open PRs at F0 live `gh` snapshot):

| Status | Count | Issues |
| --- | ---: | --- |
| `VERIFIED_RESOLVED` | `0` | — *(zero auto-closures; `#60` strongest owner-gated candidate, `#39`/`#61` conditional)* |
| `DUPLICATE` | `0` | — |
| `OBSOLETE` | `0` | — |
| `APPROVAL_BLOCKED` | `6` | `#31`, `#35`, `#36`, `#43`, `#50`, `#68` |
| `HARDWARE_BLOCKED` | `4` | `#28` (`>=48 GiB` RAM), `#42` (multi-GPU/other SM), `#71` (physical macOS/Metal), `#72` (Win32 FerrousLLM) |
| `UNRESOLVED` | `25` | `#18`, `#26`, `#27`, `#29`, `#30`, `#32`, `#33`, `#34`, `#37`, `#38`, `#39`, `#41`, `#44`, `#45`, `#49`, `#51`, `#52`, `#53`, `#54`, `#55`, `#59`, `#60`, `#61`, `#69`, `#96` |
| **Total** | **`35`** | **Exact match vs live GitHub snapshot** |

Verified Z10-Final closures of sub-items (without fabricating full issue closures): `#14` (`zwaan/native.py` `import os` + SSE `{"content":d,"text":d}`), `#15` (`PagedKvParams` re-export), `Z10B-09` (`zwaan_qwen2_runner.cpp:259` `req_fa_probe`), `engine/types.rs:7` stale comment, `PushResult::Closed` immediate cancel, `MoEStreamer` repacked-tensor guard, `ZwaanBufferPool` overflow + post-alloc cap, `MgpuTransferEngine` offset P2P fallback, `PagedKvCache::migrate_seq` rollback/deferred COW, `D-11` frag scaling + `PostModelLoad` timeout fix, `ExpertCache` resize/meta wiring/ratchet fixes, `nemotron_h` underscore fix, `rwkv7` `wkv_head_size % 64` guard, and `zwaan_arch_mla.cpp` YaRN `ext_factor==0` fix.

---

## 2. Canonical Model & Quantization Compatibility Registry

Canonical sources: [`docs/architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) (`40cb812`, `zwaan.compat_registry.v1`), [`docs/architecture/compatibility-registry.schema.json`](../architecture/compatibility-registry.schema.json), [`docs/architecture/z10f-architecture-expansion-plan.md`](../architecture/z10f-architecture-expansion-plan.md), and [`docs/architecture/z10f-subsystem-abi-escalations.md`](../architecture/z10f-subsystem-abi-escalations.md).

- **`159` unique architectures** · **`33` reusable primitives** · **`44` pinned `ggml_type` enums (`1579b02`)** · **`0` missing repo paths in `evidence_refs`** (external citations point strictly to `scratch/llama.cpp-v240/...`).
- **Status breakdown:** `VERIFIED_REAL_MODEL: 7` (`qwen2`, `qwen3`, `llama` [`SmolLM2-135M`], `gemma3`, `olmoe`, `gemma4-dense`, `qwen35`), `VERIFIED_SYNTHETIC: 65` (`12` prior + `42` `arch-dense` dense/MoE incl. `llama4` Scout/Maverick + `11` `arch-hybrid` E2E SSM/ShortConv/hybrid/RWKV), `PARTIAL: 10` (`gemma4-moe`, `qwen4exp`, `kimi-linear`, `rwkv6qwen2`, `bitnet` [`TQ1_0`/`TQ2_0` CPU-only], `bert`, `nomic-bert`, `jina-bert-v2`, `modern-bert`, `gritlm`), `UNSUPPORTED: 77` (incl. `gemma3n`, `deepseek32/4/41`, `apertus`, `cohere2moe`, `exaone-moe`, `seed_oss`, `jais2`, `ernie4_5*`, `minicpm*`, `step35`, `mimo2`, `plamo2`, T5/multimodal VLMs).
- **Per-backend honesty:** All `53` newly expanded Z10-Final entries stay `cpu_x86_64: VERIFIED_SYNTHETIC`, `cuda_sm86: IMPLEMENTED_UNVERIFIED`, `cuda_sm75: IMPLEMENTED_UNVERIFIED`, `metal/vulkan/rocm: HARDWARE_BLOCKED`. Only `qwen35` promoted `cuda_sm75` to `VERIFIED_REAL_MODEL` (Colab T4 C2 `176.31/13.24 tok/s`, `exact=True`).
- **Drift check:** `generate_compat_docs.py --check` passed `3/3` (`README.md`, `README_TR.md`, `docs/guides/matrices-and-limitations.md`); `compatibility_discovery.py --self-test` passed (corrupt registry surfaces `registry_load_failed:` without silent catch).

---

## 3. Independent Final Test & CI Matrix (`bd39249`)

All local builds executed strictly in `/tmp/z10f-final-verify-build` (CPU-only `-j 2`, unmodified `ggml-base` `1579b02` read-only):

| Gate / Suite | Result | Measured Output |
| --- | --- | --- |
| C99 ABI header (`include/zwaan_engine.h`) | `PASS` | `ZWAAN_ENGINE_ABI_VERSION 1u`, `47/47` unique `ZWAAN_API`, `cc -std=c99 -Wall -Wextra -Werror -pedantic -fsyntax-only` RC=0 |
| C99 ABI runtime (`test_zwaan_c99_abi.c`) | `PASS` | `cc -std=c99 -Wall -Wextra -Werror -ldl`; `impl=zwaan_native backend=cpu devices=1`; `EXPORTED_T_ZWAAN=47` *(note: `-pedantic` flags POSIX `dlsym` `void*`->fn-ptr casts at L180-186)* |
| `ldd` closure (all 3 `.so`s) | `PASS` | `libzwaan_native_{core,runtime,engine}.so`: `CLEAN` (`ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `ZERO_PYTHON`) |
| `test_zwaan_hybrid_e2e` | `PASS` | **`208 pass, 0 fail`** (11 families E2E via `zwaan_model_load` -> `Qwen2Runner` -> C99 ABI + 7 neg controls) |
| `test_zwaan_arch_dense_moe_expanded` | `PASS` | **`793 PASS, 0 FAIL`** (`49/49` synthetic configs) |
| `test_zwaan_arch_hybrid_ssm` | `PASS` | **`225 pass, 0 fail`** |
| `test_zwaan_arch_encoder_embed` | `PASS` | **`40 pass, 0 fail`** |
| `test_zwaan_z4_architectures` | `PASS` | **`143 PASS, 0 FAIL`** (`e5f3f81` fixed `neg[openai_moe]`) |
| `test_zwaan_z4_hybrid` | `PASS` | **`327 PASS, 0 FAIL`** (`worst_max_abs=0.000e+00`) |
| `test_zwaan_z10b_d04_d10` | `PASS` | **`40 PASS, 0 FAIL`** (`N=8`: `raw=0.3066ms`, `cpu_repack=0.1511ms`, `zwaan_q40_avx512_vnni=0.1148ms`, `cos=0.999993`) |
| `test_zwaan_z10f_adaptive_serving` | `PASS` | **`35 pass, 0 fail`** |
| `test_zwaan_repack_loader` | `PASS` | **`112 PASS, 0 FAIL`** |
| `test_zwaan_repack_rollback` | `PASS` | **`241 PASS, 0 FAIL`** |
| `test_zwaan_z72_paged_kv` | `PASS` | **`297 passed, 0 failed`** (`attach_1024=0.009 ms`, `rss_file_delta=0 KiB`) |
| `test_zwaan_z9_mgpu` | `PASS` | **`125 passed, 0 failed`** (synthetic only) |
| `test_zwaan_expert_cache` | `PASS` | `ALL Z6.2 EXPERT CACHE UNIT & RUNTIME CONCURRENCY TESTS PASSED` (`max_eval_ns=387`) |
| `test_zwaan_z8_format_quant` | `PASS` | **`154 PASS, 0 FAIL`** |
| `test_zwaan_z10b_kernels` | `PASS` | **`64 PASS, 0 FAIL`** |
| `cargo fmt --all -- --check` | `PASS` | RC=0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | `PASS` | RC=0 (`5.68s`) |
| `cargo test --workspace -j 2` | `PASS` | **`218 passed, 0 failed, 8 ignored`** *(run w/ `NO_PROXY=127.0.0.1,localhost` due to sandbox proxy)* |
| `pytest` (5 baseline/registry files) | `PASS` | **`91 passed in 3.36s`** *(run w/ loopback `NO_PROXY`)* |
| `pytest tests/test_colab_substrate.py` | `PASS` | **`5 passed in 0.16s`** |
| `verify_provenance.py` | `PASS` | **`7/7 PASS`, `files_checked=1094, errors=0`** |
| `generate_sbom.py --self-test` | `PASS` | `rust_pkgs=149, py_runtime_deps=0, ggml_rev=1579b0254527, pr33386_sha256=9b1f8482839d` |
| `generate_compat_docs.py --check` | `PASS` | `3/3 OK` (`README.md`, `README_TR.md`, `docs/guides/matrices-and-limitations.md`) |
| `compatibility_discovery.py --self-test` | `PASS` | RC=0 |
| Colab T4 `SM75` `C1` (`7b1bb91` rerun) | `PASS` | **`16/16` C++ suites `rc=0`** on physical Tesla T4 VM (`docs/measurements/z10f-colab-sm75/integrated-rerun/c1_result.json`) |
| Hosted CI workflows (`16` `.yml` files) | Audited | `100%` SHA-pinned `uses:`; `nightly.yml` ROCm image digest-pinned; `ci.yml` `bash -n scripts/*.sh`; `hardware-manual.yml` dead input removed; `windows-ci.yml` omits `pr33386` (parity gap logged) |

*(Prior ASan/UBSan/LSan CPU subset verified by `native-exec` at `0e3a4e3`: `z10f_adaptive_serving 35/0`, `z10b_d04_d10 40/0`, `z9_mgpu 125/0`, `z72_paged_kv 297/0` — zero leaks; not re-executed in Phase 3.)*

---

## 4. Matched Performance Results (Independent Colab Tesla T4 `SM75`)

Source: [`docs/measurements/z10f-colab-sm75/REPORT.md`](../measurements/z10f-colab-sm75/REPORT.md) (`COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`, driver `580.82.07`, `8` vCPU Xeon AVX-512, `52214 MiB` RAM, Tier-1 `0.1.0b5` `libggml-cuda.so` + isolated `cu12`; total F1 CU delta **`1.62 CU`**, `3821.80 -> 3820.18 CU`, `session_terminated: true`, `0.00/hr`, `0` active assignments). **Never merged with RTX 3050 Ti data.**

- **Integrated `7b1bb91` rerun (`integrated-rerun/`, `0.44 CU`, `engine` tree `aab2ee272a13`):**
  - `C2` (`4/4` OK): `qwen25_q40` `310.9/50.2` (`exact=True`), `qwen35_q40` `176.3/13.2` (`exact=True`), `gemma3_q40` `290.7/83.6` (`exact=False`), `olmoe_q40` `186.3/22.7` (`exact=False`).
  - `C3` (`PASS`, `repack=48`, `skip=none`, `swap_d=0.0`): no-EC `31.51/77.92 -> 45.15/126.64 tok/s` (`+43.3%/+62.5%`, `no_ec_first_diff_pos=1`); EC256 `56.78/79.19 -> 66.82/128.15 tok/s` (`exact=True`); `native == ec256_off == ec256_native` (`d1a5cacdb3ff5b45`) vs `off` (`76a9c537e696ffaf`); raw top-2 logit margin `NOT_MEASURED`. `D-11` Exp A–D `PASS` (`Exp C`: `native_d04=70.77 > off=56.70 > default=50.63 > ggml=41.23 tok/s`).
  - `C5` (`PARTIAL` in `c5_result.json`, `REPORT.md`, `cu_accounting.json` — `outcome.json` recorded `PASS` due to `poll_worker` exit-race before `C5_done.json`, explicitly disclosed): `5/6 PASS` (`qwen25_05b_gpu` `-0.24%`, `qwen35_08b_gpu` `-0.01%`, `olmoe_q40_gpu` `-0.63%`, `olmoe_q40_moecpu_default` `+2.29% dec / -0.73% pp` `exact=True`, `olmoe_q40_moecpu_lfu_256` **`+36.20%`** `exact=True`); `1/6 REJECT`: `olmoe_q40_moecpu_d04_vs_base` (`dec +50.24%`, `pp +59.84%`, `rss +49.86 MiB`, `token_parity_exact=False`).
- **Matched `e5c3b3f` run (`matched-c0-c5/`, `0.42 CU`, `C4` included):** `BENNY-9.3` `15/15 OK` (`domain_profile_plus_adaptive` `81.25/62.62 tok/s`), `#39` `qwen25_q40` `2K..64K` `5/5 OK` (`c65536=295.24 dec`, `vram_d=1198 MiB`); `C5` was `4/6 PASS` + `2/6 REJECT` (`olmoe_q40_moecpu_default` recovered to `PASS` in `7b1bb91`).
- **Patch decision (`D-04`):** `engine/patches/ggml-cpu-q40-repack-pr33386.patch` stays **`INTERIM_RETAINED`** (native `Q4_K` repack absent; `Q2_K` disabled; `no_ec` tok-1 tie logged).

---

## 5. Physical vs. Synthetic Verification Coverage

- **Physically Verified (`VERIFIED_REAL_MODEL`):** `7` architectures on Linux CPU / prior RTX 3050 Ti `SM86` (`61c1824`); `4` real models on independent Colab Tesla T4 `SM75` (`qwen2`, `qwen35`, `gemma3`, `olmoe`, w/ `exact=True/False` per model). `ZWAAN_ENGINE_ABI_VERSION = 1u` (`F16` KV default).
- **Synthetic Only (`VERIFIED_SYNTHETIC` — NOT real-model or GPU-verified):** `65` architectures (`53` new Z10-Final CPU-only synthetic), `zwaan_mgpu_*` (`125/0`), `zwaan_core::distributed` (`15/15`), `zwaan_safetensors_loader.cpp` (compiled, not runner-wired), `ZwaanBlockQ4_0x8` unit microbench (`40/0`; real OLMoE `Q4_0` tested on SM75 C3 only), `Q4_0` KV (`EXPERIMENTAL` off-default: `PPL 774.173`).
- **Not Tested / Hardware-Blocked:** Local RTX 3050 Ti post-`bd39249` Stage 4 / cooling-suspended cells, `L4`/`A100`/`H100`/Blackwell, physical multi-GPU, physical Apple Silicon / Metal (`#71`), AMD ROCm, discrete Vulkan, Linux ARM64, Windows post-`beta.2`, Win32 FerrousLLM (`#72`), and `>=48 GiB` RAM `qwen4exp pp>2048` (`#28`).

---

## 6. Repository Cleanup & Size-Ceiling Report

- **Whole-repo scan (`bd39249`, `519` source/test files):** **`0` files `>=1000L`** (baseline `e5c3b3f` had `2`: `v240_cross_vendor.rs` `1177L` and `z3_scheduler_suite.rs` `1122L`, both split cleanly with `6/6` and `9 -> 10` tests preserved). `11` files sit at `950–999L` (`serving_ext.rs` 984, `controller.rs` 979, `policy.rs` 976, `placement.rs` 976, `z7_scheduler_adaptive.rs` 971, `z9_distributed_foundations.rs` 966, `colab_z10b_worker.py` 961, `z9_external_hw_kit.py` 958, `planner/mod.rs` 954, `inprocess.rs` 952, `z7_serving_integration.rs` 950) and `51` at `800–949L`.
- **Cleanups executed:** `repository.json` `argus -> zwaan-inference`, `rocm_headless_bench.sh` `ARGUS_AUTO=1` + health timeout + SSH `printf %q`, `build_backend.sh` nested defaults, `setup_headless.sh` comments, `engine/types.rs:7` doc comment, `zwaan_arch_desc.cpp` dead shadowed branch & stale `Z4.1b`/`Z8.1` strings. Historical `docs/measurements/**`, `integrations/llama.cpp/argus.patch`, and `pr33386` preserved untouched.
- **Deferred cleanup (`z10f-repo-debt-audit.md`):** `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT`, `Z10B-28` dedup helpers, `#43` legacy retirement (gated), and remote Dependabot/branch hygiene (no remote mutations executed).

---

## 7. Documentation Consistency Report

- Audited in [`docs/plans/z10f-documentation-audit.md`](z10f-documentation-audit.md) (`3c76b81`, `a243202`, `17ff7fc`): all `6` previously unqualified `"zero GGML patches"` docs corrected to `INTERIM_RETAINED` `pr33386`; `inprocess` + `native` defaults synced; `7` expanded stale docs (`AGENTS.md`, `docs/hardware/compatibility.md`, `docs/openai-compatibility.md`, `docs/packaging/pypi-readme.md`, `docs/api/c-abi.md`, `docs/getting-started/quickstart.md`, `docs/getting-started/troubleshooting.md`) updated; archival banners added to superseded launch/sprint drafts.
- `generate_compat_docs.py --check` `3/3 PASS`; `docs/releases/v0.1.0-draft.md` strictly labeled `DRAFT — NOT PUBLISHED`; frozen `CHANGELOG.md` untouched.

---

## 8. Security, Licensing & Supply Chain Report

Source: [`docs/security/z10f-security-licensing-audit.md`](../security/z10f-security-licensing-audit.md) (`9e5c69e`, `90dd94a`, `bd39249`).

- **Fixed in Z10-Final:** root `LICENSES/{Apache-2.0,MIT}.txt` (verbatim copies of `.reuse/LICENSES/*`, zero license term edits), `.dockerignore` exclusions (`argus_cache`, `integrations`, `.env*`, `*.pem`, `*.key`), all 4 Dockerfiles hardened (`USER zwaan`, loopback `127.0.0.1:8090`, auth opt-in documented), `nightly.yml` ROCm digest pin, `build_native_wheel.py` forbidden NVIDIA lib guard (`libnvrtc*`, `libcudnn*`, `libcuda.so*`), `generate_sbom.py` full lockfile digest + `SOURCE_DATE_EPOCH` determinism test, and `rocm_headless_bench.sh` SSH `%q` escaping.
- **Verified clean:** `verify_provenance.py` `7/7 PASS` (`1094` files, `0` secrets, `0` telemetry SDKs), `100%` SHA-pinned GitHub Actions (`16` workflows).
- **Open hardening / owner-gated (non-blocking for draft, tracked honestly):** `102/114` Rust `unsafe {` blocks lack `// SAFETY:` comments; unverified `curl sh.rustup.rs` & `cuda_12.8.0_windows_network.exe` downloads in CI/Docker; container builds `NOT_TESTED`; `cargo-deny`, `cargo-audit`, `reuse`, `patchelf`, `auditwheel`, `twine` absent locally; `0/32` signed Git tags; ruleset `29885886` split; `IP-01..IP-09` counsel items (incl. CUDA 12.8 `cudart` audit).

---

## 9. Install, Packaging & Distribution Verification

Source: [`docs/plans/z10f-cicd-distribution-report.md`](z10f-cicd-distribution-report.md) (`bd39249`, verified against `17ff7fc` — only docs changed in `17ff7fc..bd39249`):

- Clean `sdist` (`745K`, `sha256: eb398ec8ccee53a5ad1953feb6c764d09b23a1455e317a1f8c4d72090a5f6218`): includes new Z10-Final `.cpp`/`.h` + `LICENSES/*`, excludes legacy/reference trees.
- Clean `linux_x86_64` wheel (`14.37 MiB`, `libs=19`, `bins=2`, `sha256: 6224c61c866121975e89be83a929b078b37747a4f2665711adc01ff7467b11bc`; `manylinux_2_28` correctly rejected host glibc `>2.28`).
- Fresh venv lifecycle: clean install `PASS`, `runtime_reqs == []`, `zwaan`/`zwaand 0.1.0-beta.5`, `from zwaan import PagedKvParams`, `NativeEngine` (`zwaan_native`, `cpu`, `capability_flags=316`, zero `libllama`/`libgomp` in `/proc/self/maps`), clean uninstall `PASS`. *(Remote PyPI `0.1.0b5` upgrade and Win/macOS release workflows remain `NOT_TESTED` offline.)*

---

## 10. Remaining Hardware, Access & Approval Blockers

| Category | Blockers |
| --- | --- |
| **Hardware / Cooling** | Local RTX 3050 Ti cooling maintenance (Stage 4 / post-`bd39249` SM86 re-check); `#28` (`>=48 GiB` RAM `qwen4exp pp>2048`); `#42` (multi-GPU / L4 / A100 / H100 / ROCm / Vulkan); `#71` (physical macOS/Metal + signing/notarization); `#72` (Win32 FerrousLLM); Windows post-`beta.2` physical run; real checkpoints for `65` synthetic-only families. |
| **Technical / Deferred** | `D-04` native `Q4_K` repack (`pr33386` `INTERIM_RETAINED`); `C5` `olmoe_q40_moecpu_d04_vs_base` tok-1 logit-margin capture; `Q4_0` KV quality (`EXPERIMENTAL`); `kimi-linear`/`rwkv6qwen2`/`bitnet` CUDA/encoders (`PARTIAL`); `MXFP4`/`NVFP4`/`F8_E4M3` fail-closed; `windows-ci.yml` `pr33386` parity; `102/114` Rust `unsafe` `// SAFETY:` comments; `outcome.json` exit-race fix in `colab_z10b_suite.py`; `rustup`/CUDA installer SHA pins; `11` files at `950–999L`. |
| **Access / Offline Tools** | `cargo-deny`, `cargo-audit`, `reuse`, `patchelf`, `auditwheel`, `twine`, `manylinux_2_28` Docker build, remote PyPI `0.1.0b5 -> 0.1.0` upgrade test. |
| **Maintainer / Legal Approval** | `#31` (persistent KV manifest), `#35`/`#36` (upstream/policy gates), `#43` (G5 legacy retirement), `#50` (repo/release gate), `#68` (schema-v3), `v0.1.0` version bump/`CHANGELOG.md`/`git tag -s`, ruleset `29885886` split, `actions/attest-build-provenance` + SBOM release attachments, `IP-01..IP-09` counsel review, remote branch cleanup. |
