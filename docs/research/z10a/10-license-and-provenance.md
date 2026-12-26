# Z10-A.7 — License, Attribution & Technical Provenance Inventory

- **Snapshot audited:** `origin/main` @ `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`513` commits; `30` `v*` tags + `2` `archive/*` tags)
- **Worktree:** `scratch/wt-zwaan-z10a-research` (read-only technical inventory; zero code/license edits, no commit/push)
- **Scope:** Apache-2.0 compliance inventory, third-party/community attributions, patch & binary redistribution boundaries, supply-chain/provenance readiness, and structural alignment with the **"Free Engine, Paid Expertise"** commercial direction.

> [!IMPORTANT]
> **Strict Guardrails — Technical Inventory Only.**
> This document is **not** legal advice, contains **no** legal rulings, proposes **no** license changes, makes **no** plagiarism accusations, and recommends **no** DMCA, takedown, or external outreach actions. Every item is explicitly tagged:
> - **`[VERIFIED]`** — directly observed in git tree, files, workflows, or command output.
> - **`[INFERRED]`** — technical inference from verified facts (not directly tested end-to-end).
> - **`[COUNSEL-NEEDED]`** — question requiring qualified IP/open-source legal counsel before policy or commercial commitments.

---

## 1. Apache-2.0 & Repository License Inventory

| Item / Path | Observed State | Status Tag | Technical Notes / Gap |
|---|---|---|---|
| `LICENSE` | `189` lines; standard Apache License 2.0 text; appendix copyright line `Copyright 2026 Muhammed Emin Çelik` | `[VERIFIED]` | Clean canonical root license. Legal entity assignment (individual vs Zwaan Labs entity) is `[COUNSEL-NEEDED]`. |
| `THIRD_PARTY_LICENSES.txt` | `57` lines; covers (1) GGML MIT (`Copyright (c) 2023-2026 The ggml authors`) + PR `#33386` MIT note, (2) Rust permissive license list, (3) CUDA runtime NOT redistributed, (4) `llama.cpp` NOT bundled (MIT) | `[VERIFIED]` | Included in sdist (`MANIFEST.in:2`), Python wheels (`pyproject.toml:14`, `build_native_wheel.py:437,465`), Windows ZIP (`build_windows_zip.py:228`), macOS tarball (`build_macos_tarball.py:296`). |
| `NOTICE` file | **ABSENT** (`git ls-files 'NOTICE*'` returned empty) | `[VERIFIED]` | Apache-2.0 §4(d) applies only *if* a `NOTICE` file exists. Downstream redistributors currently rely on `THIRD_PARTY_LICENSES.txt` for attribution notices. Whether to create a canonical `NOTICE` file (and consolidate non-license notices there) is `[COUNSEL-NEEDED]`. |
| `SPDX-License-Identifier` headers | **`0 / 348`** tracked code files in `engine/`, `include/`, `rust/crates/`, `zwaan/`, `tools/`, `tests/`, `argus_cache/` (`*.c,cc,cpp,h,hpp,rs,py,cmake`) | `[VERIFIED]` | Zero REUSE/SPDX machine-readable per-file headers exist today. Adding headers would improve automated SBOM/license scanners (`reuse`, `scancode`), especially for files adapted from or shipped alongside third-party code. |
| `pyproject.toml` | `name = "zwaan-inference"`, `version = "0.1.0b5"`, `license = "Apache-2.0"`, `license-files = ["LICENSE", "THIRD_PARTY_LICENSES.txt"]`, **`dependencies = []`**, optional `[cuda]` extra pins `zwaan-inference-cuda==0.1.0b5` | `[VERIFIED]` | Zero third-party Python runtime deps (stdlib `ZwaanClient`, `ctypes` `NativeEngine`). `dev = ["pytest", "ruff"]` only. PEP 639 license metadata aligned. |
| `rust/Cargo.toml` | `version = "0.1.0-beta.5"`, `edition = "2021"`, `license = "Apache-2.0"`, `authors = ["Muhammed Emin Çelik"]`; 3 workspace crates (`zwaan-core`, `zwaand`, `zwaan-cli`); 14 direct crates | `[VERIFIED]` | Direct deps: `axum`, `clap`, `futures-util`, `libc`, `libloading`, `reqwest`, `serde`, `serde_json`, `tempfile`, `thiserror`, `tokio`, `tokio-stream`, `tracing`, `tracing-subscriber`. |
| `rust/Cargo.lock` | **`149`** locked `[[package]]` entries | `[VERIFIED]` | Locked deterministically; transitive license scan was not executed offline in this sandbox (`cargo-deny` unavailable locally). |
| `rust/deny.toml` | Allows 8 permissive licenses: `Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `MIT`, `Unicode-3.0`, `Zlib`; `wildcards = "deny"`, `unknown-registry = "deny"`, `unknown-git = "deny"`, `allow-registry = crates.io` | `[VERIFIED]` | **CI Gap:** `cargo deny ... check licenses advisories` executes **only** in `.github/workflows/nightly.yml:30`, **not** as a required PR gate in `ci.yml`. `rust/deny.toml` also sets `ignore = []` (strict). |
| `MANIFEST.in` | Includes `LICENSE`, `THIRD_PARTY_LICENSES.txt`, `include/*.h`, `engine/{CMakeLists.txt,*.h,*.cpp}`, `engine/cmake`, `zwaan/*.py`. Prunes `argus_cache`, `integrations`, `include/argus_engine.h`, `engine/src/argus_abi_compat.cpp`, `engine/src/llama_ref_*`, `tests/test_native_libargus.py`. | `[VERIFIED]` | **Minor gap:** `MANIFEST.in` does **not** include `engine/patches/` even though `THIRD_PARTY_LICENSES.txt:36` cites `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (not an issue for runtime wheels built from patched GGML, but noted for source-sdist completeness `[INFERRED]`). |
| `SECURITY.md` | Email contact `memineminm120@gmail.com`; notes GitHub Private Vulnerability Reporting pending activation | `[VERIFIED]` | Also states supported line "targeting `v3.0.0`", drifting from actual `0.1.0-beta.5` version line (doc hygiene gap). |
| `CONTRIBUTING.md`, `GOVERNANCE.md`, `AI_POLICY.md` | Equal human/AI review standard; contributor confirms license compatibility & third-party attribution (`AI_POLICY.md:25`); no CLA/DCO; single maintainer (`@Zwannfrederick`) | `[VERIFIED]` | Relies on Apache-2.0 §5 default inbound=outbound contribution terms. |

---

## 2. External Substrates & Patch Provenance (`GGML`, `engine/patches/`, `argus.patch`)

### 2.1 Pinned GGML Substrate (`engine/cmake/ggml_substrate/`)
- **Pinned revision:** `1579b02545274244eb159d204218d8dfab37baf0` (`https://github.com/ggml-org/llama.cpp.git`), MIT License `[VERIFIED]`.
- **Isolation mechanism:** `engine/cmake/ggml_substrate/CMakeLists.txt` builds only `ggml/`; CI/Docker workflows physically delete `src/`, `include/`, `common/`, `tools/`, `examples/` prior to build (`publish-pypi.yml:113`, `ci.yml`, `docker/Dockerfile.*`) `[VERIFIED]`.
- **Zero `libllama` enforcement:** `build_native_wheel.py:110-111,135-137`, `build_windows_zip.py:25`, and `build_macos_tarball.py:38` fail closed on `libllama`, `llama.dll`, `libargus`, or `llama_*` dynamic symbols `[VERIFIED]`.
- **Zero `libgomp` enforcement:** `build_native_wheel.py:112,115` rejects `libgomp` in both CPU and CUDA wheels (`-DGGML_OPENMP=OFF` + Z6.7 persistent threadpool) `[VERIFIED]`.

### 2.2 `engine/patches/ggml-cpu-q40-repack-pr33386.patch` — **ACTIVELY APPLIED (NOT Archived-Only)**
- **SHA-256:** `9b1f8482839d0d8ec8a4fde5467b59a4d9e6818dd2c781d7bf3937d08be94fdb` `[VERIFIED]`.
- **Upstream provenance in header:** `https://github.com/ggml-org/llama.cpp/pull/33386`, Author `MrDiyaRoy`, License `MIT`, target `ggml/src/ggml-cpu/arch/x86/repack.cpp` at `1579b02` `[VERIFIED]`.
- **Local modifications disclosed inside patch header & `THIRD_PARTY_LICENSES.txt:35-38`:**
  1. `0x08` nibble XOR fix in `unpack_q4_nibbles_{avx2,avx512}` for `1579b02` `make_block_q4_0x8` compatibility.
  2. Explicit `#include <type_traits>` and `#include <vector>`.
  3. Fixed stack buffers (`512 × 16 int32_t`) replacing unconditional `std::vector` heap allocations inside `gemm()`.
- **Where actively applied (`[VERIFIED]`):**
  - `.github/workflows/ci.yml:225,401` (`native-independence`, `native-wheel-linux`)
  - `.github/workflows/publish-pypi.yml:114` (`build-cpu` shipping wheel)
  - `.github/workflows/windows-ci.yml:99`
  - `.github/workflows/release-windows.yml:112,281` (added in `5cf7b9a`)
  - `.github/workflows/macos-ci.yml:173,584`
  - `.github/workflows/release-macos.yml:174` (added in `5cf7b9a`)
  - `scripts/build_backend.sh:162-168`
- **Where NOT applied (`[VERIFIED]`):** `cuda-substrate-cache.yml` and `validate-cuda-substrate-cache.yml` (zero hits for `pr33386`), preserving unpatched CUDA substrate cache `#48`.
- **Important reporting discrepancy:** Z6/Z7 summaries (`docs/development/z6-sprint-summary.md:27`, `docs/development/z7-sprint-summary.md:36`, `docs/measurements/z7-final-report/REPORT.md:263`) summarize the local benchmark substrate as *"zero GGML patches"*, which accurately describes local Z6/Z7 benchmark builds and CUDA substrate cache, **but does not accurately describe release CPU artifacts** built by `publish-pypi.yml` / `release-windows.yml` / `release-macos.yml`. Recommended wording going forward: *"zero CUDA/core GGML patches; CPU-only MIT PR `#33386` patch (with local `^0x08` fix) applied in CI/release CPU builds."*
- **MIT compliance check note:** `THIRD_PARTY_LICENSES.txt:35-38` credits `MrDiyaRoy` and MIT; full verbatim MIT copyright line for `MrDiyaRoy` (if distinct from "The ggml authors") is not separately quoted `[VERIFIED]` — confirm whether separate copyright line is desired `[COUNSEL-NEEDED]`.

### 2.3 `integrations/llama.cpp/argus.patch` — **Temporary Reference / Oracle Only**
- **SHA-256:** `8fbb1280b88efb3a9d1bf24b4f58478459992e6ba00d4d4be891866185a97acf` (`183,514 B` exact match vs `v2.3.0:integrations/llama.cpp/argus.patch` per archive manifest) `[VERIFIED]`.
- **Status:** Never bundled in sdist (`MANIFEST.in:14`), wheels, Windows ZIPs, macOS tarballs, or native Dockerfiles (`docker/Dockerfile.{cpu,cuda,rocm,vulkan}`). Applied only in CI conditional reference jobs (`ci.yml:485,522`, `nightly.yml:98`) and manual opt-in scripts (`scripts/build_backend.sh:151`, `scripts/rocm_headless_bench.sh:105`) `[VERIFIED]`.
- **Retirement:** Governed by `docs/architecture/zwaan-legacy-retirement-policy.md` (scheduled for removal in G5 `#43` once independent oracles & G4 native parity complete). Never renamed or rewritten per `AGENTS.md:10`.

---

## 3. Community & Third-Party Attribution Audit

| Contributor / Project | Artifact / Reference in Repo | Permission / License Basis Observed | Gaps / Notes |
|---|---|---|---|
| **GGML / `llama.cpp`** (`ggml-org`) | `THIRD_PARTY_LICENSES.txt:8-33,53-57`; `engine/cmake/ggml_substrate/` | MIT License (`Copyright (c) 2023-2026 The ggml authors`) | Cleanly attributed in `THIRD_PARTY_LICENSES.txt`. Check whether `llama.cpp` MIT notice wording ("The ggml authors") suffices alongside `PR #33386` `[COUNSEL-NEEDED]`. |
| **`MrDiyaRoy`** (`llama.cpp` PR `#33386`) | `engine/patches/ggml-cpu-q40-repack-pr33386.patch`, `THIRD_PARTY_LICENSES.txt:36-38` | MIT License (stated in patch header & `THIRD_PARTY_LICENSES.txt`) | Upstream PR commit SHA not recorded inside patch header (only PR URL `#33386`); record exact PR head SHA on next refresh `[INFERRED]`. |
| **`nootxlm`** (Hugging Face forum) | `docs/benchmarks/nootxlm-matched-comparison-protocol.md` (verbatim run sheet + additive `zwaan.nootxlm.serving.v1`); `CHANGELOG.md`, `v0.1.0-alpha.5`, `v0.1.0-beta.5`, `z6/z7` reports | Explicit Apache-2.0 inclusion permission cited in protocol header (HF post `#14`, `2026-12-19T23:09:39Z`) with run sheet preserved unchanged | `[VERIFIED]` in repo text (external HF URL not re-fetched offline). Consider mirroring brief attribution line in `NOTICE` if created `[COUNSEL-NEEDED]`. |
| **Benny Labs** (Hugging Face forum) | `docs/roadmap/post-alpha-backlog.md:45,83,106`, `docs/benchmarks/methodology.md:27-28`, `docs/research/ggml-fattn-fp16acc/README.md:76-80`, `repro_tile_aligned_kv.cpp:2`, `serving_ext.rs` / `z7-final-report` | Research methodology & benchmark feedback attribution (no copied proprietary code observed) | `[VERIFIED]` credited accurately; clearly separates external findings (`0.26×` / `2.32×` at `~8%` hit) from Zwaan measurements. |
| **Shifu / `shifulegend/project-zero`** | `docs/research/project-zero-cpu-inference.md` (audit of commit `ebb87b1`), `docs/releases/v0.1.0-alpha.4.md:42`, `post-alpha-backlog.md:108` | MIT License (`Copyright (c) 2026 Project Zero Contributors`, cited in audit) | **GPL/LGPL hygiene note verified:** Audit explicitly warns earlier Project Zero history contained unused `ternary_matmul_lut_avx512bw.c` (`lut_mm`, GPL-3.0/LGPL-3.0-or-later) that was removed before `ebb87b1`; instructs never touching `lut_mm`-derived history `[VERIFIED]`/`[REPORTED-MEM]`. No Project Zero source files are copied into Zwaan (`[INFERRED]` from `git grep`; full AST/similarity audit not performed). |
| **`@Alias4D`** | `docs/measurements/z6-final-report/REPORT.md:217`, `docs/releases/v0.1.0-beta.5.md` | Community Windows RTX 3050 hardware report (`#93`, `#63`, `#96`) | Attributed; non-code diagnostic fixture metadata only. |

---

## 4. Distribution & Proprietary Binary Redistribution Boundaries

| Distribution Target | Builder / Config | Bundled Third-Party Binaries | Proprietary Binary Guard | Signing / Integrity |
|---|---|---|---|---|
| **PyPI sdist** (`zwaan-inference`) | `pyproject.toml`, `MANIFEST.in`, `publish-pypi.yml:104` | None (pure source) | Excludes `argus_cache/`, `integrations/`, `*.so` | PyPI OIDC + PEP 740 `attestations: true` |
| **Linux CPU wheel** (`zwaan-inference`, `manylinux_2_28_x86_64`) | `tools/packaging/build_native_wheel.py --variant cpu` | `libggml.so.1`, `libggml-base.so.1`, `libggml-cpu-*.so` (MIT, `PR #33386` applied), `zwaan`, `zwaand` | Rejects `libllama`, `libargus`, `cuda`, `cublas`, `libnvidia`, `libgomp`, dirty `RUNPATH`, `>GLIBC_2.28`, `>95 MiB` | `RECORD` SHA-256 + PyPI OIDC `attestations: true` |
| **Linux CUDA plugin wheel** (`zwaan-inference-cuda`, disjoint `zwaan_cuda/`) | `build_native_wheel.py --variant cuda` (`publish-pypi.yml`) | `libggml-cuda.so` ONLY (MIT GGML) | Rejects `libcudart*`, `libcublas*`, `libnvidia*`, `libgomp`, `libllama`, `libargus`; declares `nvidia-cuda-runtime-cu12>=12.0,<13.0` & `nvidia-cublas-cu12>=12.0,<13.0` as external `Requires-Dist` (installed under NVIDIA EULA by user's pip) | `RECORD` SHA-256 + PyPI OIDC `attestations: true` |
| **Windows x86_64 ZIPs** (`cpu` / `cuda`) | `tools/packaging/build_windows_zip.py`, `release-windows.yml` | `zwaan_native_*.dll`, `ggml*.dll` (CPU variant patched via `PR #33386`), `zwaan.exe`, `zwaand.exe`, `LICENSE`, `THIRD_PARTY_LICENSES.txt` | `FORBIDDEN_SUBSTRINGS` blocks `libllama`, `llama.dll`, `cudart`, `cublas`, `cublaslt`, `nvrtc`, `cudnn`, `libargus` | `BUILD_PROVENANCE.json` + `.sha256` sidecar; no Authenticode signing observed `[VERIFIED]` |
| **macOS tarballs** (`arm64` / `x86_64`, `cpu` / `metal`) | `tools/packaging/build_macos_tarball.py`, `release-macos.yml` | `libzwaan_native_*`, `libggml*`, `zwaan`, `zwaand`, `LICENSE`, `THIRD_PARTY_LICENSES.txt` | `FORBIDDEN_SUBSTRINGS` blocks `libllama`, `libargus`, `libcudart`, `libcublas`, `libnvidia` | `BUILD_PROVENANCE.json` + `.sha256` sidecar; **explicitly disclaims Apple Developer signing / notarization** (`build_macos_tarball.py:19`) |
| **Dockerfiles** (`cpu, cuda, rocm, vulkan`) | `docker/Dockerfile.*` | Built from source over isolated `ggml/` | Native-only (`zero libllama, zero argus.patch`) | Check digest pinning of base images in Z10 hardening `[INFERRED]` |

*Note on CUDA build-time packages:* CI installs `cuda-nvcc-12-8`, `cuda-cudart-devel-12-8`, `cuda-driver-devel-12-8`, `cuda-nvml-devel-12-8`, `libcublas-devel-12-8`, `cuda-cuobjdump-12-8` strictly in build containers; wheels link dynamically against user/PyPI NVIDIA libraries and never stage `libcudart`/`libcublas`/`libnvidia` `[VERIFIED]`. Confirm whether static CUDA device runtime (`cudart_static` if enabled by CMake) introduces any NVIDIA EULA redistribution obligation inside `libggml-cuda.so` / `ggml-cuda.dll` (`[COUNSEL-NEEDED]` — inspect `ldd`/imports of built release artifacts).

---

## 5. Technical Provenance & Supply-Chain Readiness

| Control | Current State (`origin/main @ 6c909ff7`) | Status Tag | Readiness Gap / Action (Technical) |
|---|---|---|---|
| **Commit signing** | Out of `513` commits: **`305` have `%G? = E`** (signature header present, e.g. `6033b69` signed by `GitHub <noreply@github.com>` web-flow; public keys not in local sandbox keyring) and **`208` have `%G? = N`** (unsigned, including recent Z7 commits `d0ec16d`..`6c909ff` & Dependabot rebases) | `[VERIFIED]` | Local rebase-merges drop or omit commit signatures. Enable SSH/GPG signing locally or document verified-merge policy (and check GitHub branch ruleset signature enforcement). |
| **Tag signing** | **`0 / 32`** tags signed (`30` `v*` + `2` `archive/*` all have empty `%(contents:signature)`); `alpha.1/2/3/5` and `beta.5` are lightweight commit refs (not annotated tags) | `[VERIFIED]` | `release-strategy-v3.md:18` expects signed tags at GA (`v0.1.0` / `v1.0.0`). Use annotated signed tags (`git tag -s`) for future release cuts. |
| **Tag immutability ruleset** | `GOVERNANCE.md:26` discloses live GitHub ruleset `29885886` combines creation+update+deletion under one admin bypass; split `protect-release-tags-immutable` (zero bypass) is staged in `tools/github/config/rulesets.json` | `[VERIFIED]` | Requires explicit maintainer approval to apply live ruleset split. |
| **GitHub Actions SHA pinning** | **`100%` SHA-pinned** (`0` unpinned `uses:` lines across all `.github/workflows/*.yml`) | `[VERIFIED]` | Strong baseline; maintained by Dependabot (`#86`, `#88`). |
| **PyPI Trusted Publishing & Attestations** | OIDC (`id-token: write`, zero `PYPI_API_TOKEN`), separate `pypi` / `pypi-cuda` environments, **`attestations: true`** (`publish-pypi.yml:534,558`, PEP 740 / Sigstore-backed PyPI build provenance) | `[VERIFIED]` | Operational for `zwaan-inference` & `zwaan-inference-cuda` (`v0.1.0-beta.5` published via OIDC per checkpoint). |
| **GitHub Release Attestations (Sigstore / SLSA)** | **`NOT IMPLEMENTED`** for Windows ZIPs, macOS tarballs, or Linux release wheels (`actions/attest-build-provenance` absent from workflows; `release-strategy-v3.md:62` defers to `v3.0.0`) | `[VERIFIED]` | Wire `actions/attest-build-provenance` (SHA-pinned) in `release-windows.yml`, `release-macos.yml`, and `publish-pypi.yml` when authorized for RC/GA. |
| **Artifact SHA-256 provenance** | Windows ZIP & macOS tarball emit `BUILD_PROVENANCE.json` (git SHA, UTC timestamp, toolchain, per-file SHA-256) + `.sha256` sidecar; Python wheels emit PEP 376 `RECORD` SHA-256; Z6/Z7 reports include `SHA256SUMS.txt` | `[VERIFIED]` | Add equivalent `BUILD_PROVENANCE.json` inside Linux wheels (optional) and verify deterministic timestamps/ZIP ordering for reproducibility. |
| **SBOM (CycloneDX / SPDX)** | **`NOT IMPLEMENTED`** — zero CI generation of CycloneDX or SPDX JSON (`syft`, `cargo-cyclonedx`, `spdx` absent from workflows) | `[VERIFIED]` | Strong raw inputs exist (`rust/Cargo.lock`, `pyproject.toml`, `BUILD_PROVENANCE.json`, `cuda_rpms.txt`, `LLAMA_CPP_REV`, `pr33386` patch SHA). Adding `cargo-cyclonedx` + `syft` / Python SBOM step in release workflows is low-friction once approved. |
| **Dependency / vuln scanning** | `cargo-audit` + `cargo-deny` run in `nightly.yml:26-30`; Dependabot active for Cargo & Actions (`#85`–`#88`). No `pip-audit` (zero runtime Python deps, only build/dev deps) or `ci.yml` PR-level `cargo-deny`. | `[VERIFIED]` | Promote `cargo deny check licenses advisories` to PR `ci.yml` when `rust/Cargo.{toml,lock}` changes to prevent license drift before merge. |
| **DCO / CLA status** | **NONE configured** (no DCO check, no CLA bot, no `Signed-off-by` policy). Apache-2.0 §5 default + `AI_POLICY.md` §2 contributor confirmation active. | `[VERIFIED]` | Trade-off: Apache-2.0 §5 keeps contributor friction minimal for community PRs; DCO adds explicit cert-of-origin audit trail with low friction; CLA is only relevant if relicensing/dual-licensing or commercial IP consolidation is ever desired (`[COUNSEL-NEEDED]`). |
| **Historical upstream traceability** | Single pinned `LLAMA_CPP_REV = 1579b025...` across workflows/scripts/tests (`test_import_hygiene.py:134` checks README sync); `archive/*` tags preserve old experiment heads; `z0-z6-research-archive-2026-12-26.tar.zst` preserves dirty-tree diffs & profiles with SHA-256 manifest | `[VERIFIED]` | Missing `8290bd3` (documented in `de24c4c` & `00-historical-reconstruction.md`); record upstream PR head SHAs for `pr33386` (`MrDiyaRoy`), `pr34944`, `pr31793`. |

---

## 6. Alignment with "Free Engine, Paid Expertise" Model

Reference direction (queued Commercial Strategy v1 in `~/agent-memory/projects/mamba-fix/zwaan-z7-final-checkpoint.md`, **not** yet enacted or approved for launch):

1. **Core Engine Unrestricted (`Apache-2.0`):** Keep `include/zwaan_engine.h`, `engine/`, `rust/crates/{zwaan-core,zwaan-cli,zwaand}`, and `zwaan/` permanently Apache-2.0 with zero paywalls, zero license keys, zero telemetry phone-home, and zero artificial feature/performance degradation (`[VERIFIED]` today: no telemetry, auth only protects user-configured `zwaand` endpoints).
2. **Commercial Boundary Hygiene:** Any future paid services, support SLAs, warranties (Apache-2.0 §9), or separately built enterprise components (e.g. multi-tenant SSO/billing control planes, managed cloud orchestration) belong in separate repositories/packages binding via the backend-independent C99 ABI (`zwaan_engine.h`) or OpenAI HTTP/SSE API, never co-mingled inside the Apache-2.0 engine tree `[INFERRED]`.
3. **Why Apache-2.0 + §5 Inbound=Outbound vs CLA Matters Here:**
   - Pure *"Free Engine, Paid Expertise"* (consulting, custom tuning, support, OEM integration, hosted cloud) requires **zero** relicensing rights and works cleanly under Apache-2.0 + DCO (or §5 default).
   - If future commercial products ever include **separately licensed proprietary extensions**, clear file/repo separation + `NOTICE` + contributor policy avoids ambiguity; if relicensing core were ever considered (contradicts current policy), `[COUNSEL-NEEDED]` must evaluate contributor rights and Apache-2.0 irrevocable grants (§2, §3).
4. **Trademark / Brand & Product Names:** Apache-2.0 §6 expressly does **not** grant trademark licenses. "Zwaan" / "Zwaan Labs" trademark availability, ownership (individual vs entity), and third-party mark policies (NVIDIA/CUDA, Apple/Metal, AMD/ROCm, GGUF/llama.cpp compatibility phrasing) are `[COUNSEL-NEEDED]`.
5. **No binding pricing, entity formation, or license changes** are proposed or authorized here.

---

## 7. Summary Register (`[VERIFIED]` vs `[INFERRED]` vs `[COUNSEL-NEEDED]`)

| Category | Key Items |
|---|---|
| **`[VERIFIED]` Clean** | Apache-2.0 root `LICENSE`; `THIRD_PARTY_LICENSES.txt` bundled in wheels/ZIPs/tarballs; `dependencies = []` Python; `100%` SHA-pinned GitHub Actions; OIDC PyPI Trusted Publishing with `attestations: true`; zero `libllama`/`libgomp`/NVIDIA runtime DLLs staged; `rust/deny.toml` permissive allowlist (8 licenses); `nootxlm` permission & Benny Labs / Shifu attributions documented. |
| **`[VERIFIED]` Gaps (Technical)** | No `NOTICE` file; `0 / 348` `SPDX-License-Identifier` headers; `0 / 32` signed tags & `208 / 513` unsigned commits (`305` `E` unverifiable in sandbox keyring); no CycloneDX/SPDX SBOM generation; no `actions/attest-build-provenance` on Release ZIP/tarball assets; `cargo deny` absent from PR `ci.yml`; `engine/patches/` omitted from `MANIFEST.in`; **Z6/Z7 prose discrepancy** saying "zero GGML patches" while CI/release CPU builds apply `pr33386`; `SECURITY.md` version line drift (`v3.0.0`); `build_macos_tarball.py` unsigned/unnotarized; live ruleset `29885886` drift. |
| **`[INFERRED]`** | No Project Zero (`ebb87b1`) or `lut_mm` source code copied into Zwaan (requires formal scan if legal certification is sought); `engine/patches/` omission from sdist does not break binary wheels; Docker base images should be checked for digest pinning; PR `#33386` exact upstream commit SHA should be recorded alongside PR URL. |
| **`[COUNSEL-NEEDED]`** | (1) Individual copyright (`Muhammed Emin Çelik`) vs future Zwaan Labs entity ownership; (2) Whether to introduce a canonical `NOTICE` file and quote `MrDiyaRoy`'s standalone MIT copyright notice; (3) Confirm static vs dynamic `cudart` linkage inside built `libggml-cuda.so`/`ggml-cuda.dll` against NVIDIA CUDA EULA; (4) DCO vs CLA vs Apache-2.0 §5-only policy given Apache-2.0 + paid expertise/services roadmap; (5) Trademark clearance for "Zwaan" / "Zwaan Labs" and nominative fair-use phrasing for third-party hardware/model marks; (6) Formal verification of AI-assisted contribution copyrightability rules (jurisdiction-dependent) relative to `AI_POLICY.md`. |
