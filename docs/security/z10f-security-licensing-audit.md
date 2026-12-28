# Z10-Final F8 Security, Licensing & Supply Chain Audit

- **Branch / Worktree:** `sprint/z10f-consolidate` (`scratch/wt-zwaan-z10f-consolidate`)
- **Evaluated Integrated Commit:** `0353a0bcdc92169332eeff2f81dcca969182c2fa` (prior gates: `c27d79f`, `c6f5e8c`, `17ff7fc`, initial pass `e5c3b3f`)
- **Prior Baseline:** [`docs/security/b5-security-provenance-report.md`](b5-security-provenance-report.md) (`b9894d9c`) and [`docs/security/counsel-checklist.md`](counsel-checklist.md) (`Z10B-42`).
- **Hard Guardrails Honored:** Zero license term or ownership changes; zero remote settings/ruleset/signing mutations; zero new runtime dependencies; `pyproject.toml`, `rust/Cargo.toml`, `LICENSE` untouched.

> [!IMPORTANT]
> **Not Legal Advice.** Findings marked `[COUNSEL-NEEDED]` require qualified IP / open-source counsel review. No external legal, DMCA, or enforcement action is authorized by this report.

---

## 1. Fresh Security & Provenance Metrics (`e5c3b3f` + F8 Fixes)

| Metric | Value | Evidence / Status |
|---|---|---|
| Tracked files checked (`verify_provenance.py`) | `1,156` files at `0353a0b`, `0` errors (`7/7` checks PASS; `1,136` at `c27d79f`, `1,095` at `37f2012`, `1,094` at `17ff7fc`, `1,000` at `e5c3b3f`) | `[VERIFIED]` `verify_provenance.py` + `--self-test` (`6` negative cases) |
| Git commits / signature status (`%G?`) | `583` total: `335 E` (signed, key absent locally), `248 N` (unsigned) | `[VERIFIED]` `git rev-list --count HEAD`, `git log --format='%G?'` |
| Git tags / signed tags | `32` total, **`0` signed** | `[VERIFIED]` `git for-each-ref refs/tags` + `git tag -v` |
| `rust/Cargo.lock` packages | `149` total (`3` workspace: `zwaan-cli`, `zwaan-core`, `zwaand`; `146` `crates.io`) | `[VERIFIED]` `tomllib` parse |
| Python runtime dependencies | **`0`** (`dependencies = []`) | `[VERIFIED]` `pyproject.toml` |
| `deny.toml` vs `rust/deny.toml` | Identical 8 permissive licenses, `wildcards="deny"`, `unknown-registry="deny"`, `unknown-git="deny"`, `advisories.ignore=[]` | `[VERIFIED]` `git diff c6f5e8c..c27d79f` on `rust/Cargo.{toml,lock}`, `deny.toml`, `rust/deny.toml` is empty (tools absent from `PATH` during Step 3D). Prior live `cargo-deny 0.19.0`: `advisories ok, licenses ok, sources ok, bans FAILED` (solely `bug[unresolved-workspace-dependency]` false-positive on path-only `zwaan-core.workspace = true` in `zwaan-cli`/`zwaand`, `wildcards="deny"` preserved!). Prior live `cargo-audit 0.22.1`: **`EXIT=0`** (`149` crates scanned against `1691` advisories, `0` vulnerabilities). |
| Upstream `reuse lint` | `1149 / 1149` files with copyright & license info, `0` bad/obsolete/missing/unused licenses, `0` errors (`Apache-2.0, MIT`) | `[VERIFIED]` `uvx reuse --root <wt> lint` at `0353a0b` (REUSE 3.3 compliant) |
| Secret & credential regex scan | **`0` hits** (`AKIA`, `ghp_`, `github_pat_`, `sk-`, `pypi-`, `hf_`, `xox*`, private key blocks) | `[VERIFIED]` `verify_provenance.py` + extended `git grep` |
| Telemetry/analytics SDK scan | **`0` hits** in `engine/`, `include/`, `rust/`, `zwaan/`, `tools/` | `[VERIFIED]` `verify_provenance.py` |
| Root `LICENSES/` standard SPDX texts | Added `LICENSES/Apache-2.0.txt` (`sha256:028fc602...`) and `LICENSES/MIT.txt` (`sha256:ea28fbf9...`), verbatim copies of `.reuse/LICENSES/*` | `[VERIFIED]` `sha256sum` + `uvx reuse lint` (`1149/1149` PASS) |
| SBOM generator (`generate_sbom.py`) | CycloneDX 1.5 + SPDX 2.3 deterministic for fixed `SOURCE_DATE_EPOCH`; full Rust lockfile digest added to `serialNumber` seed | `[VERIFIED]` `--self-test` at `0353a0b` (`cdx_sha256=d92daab6d94a`, `spdx_sha256=54d8ba9494d2`; prior `c27d79f` `200069a59f05`/`5513ded25297`) |
| Test-hook isolation (`#7b`) | `ZWAAN_ENABLE_TEST_HOOKS` absent from `engine/CMakeLists.txt` (OFF by default); `corrupt_seq_byte_for_test` `#ifdef`-guarded; inline internal C++ `*_for_test` helpers absent from release `.so`s | `[VERIFIED]` `nm -D/-C --defined-only` on `libzwaan_native_{core,runtime,engine}.so`: **`NONE`**; regression test `test_release_build_isolates_test_hooks` PASS |
| Interim patch `ggml-cpu-q40-repack-pr33386.patch` | `SHA-256 9b1f8482839d0d8ec8a4fde5467b59a4d9e6818dd2c781d7bf3937d08be94fdb` | `[VERIFIED]` `verify_provenance.py` |
| Reference patch `integrations/llama.cpp/argus.patch` | `SHA-256 8fbb1280b88efb3a9d1bf24b4f58478459992e6ba00d4d4be891866185a97acf` (excluded from sdist/wheel/ZIP/tarball/Docker runtime) | `[VERIFIED]` `MANIFEST.in` + `sdist` listing |
| GitHub Actions SHA pinning | `100%` of `uses:` pinned to 40-char immutable SHAs across all 16 workflows | `[VERIFIED]` `test_workflows_sha_pinning_permissions_and_pr_target_safety` |
| Workflow `image:` digest pinning | `100%` pinned after fixing `.github/workflows/nightly.yml:82` (`rocm/dev-ubuntu-24.04:6.3.3-complete@sha256:7fd3bf47...`) | `[VERIFIED]` new `test_workflow_container_images_are_digest_pinned` |
| Docker `FROM` digest pinning | `100%` of `docker/Dockerfile.*` pinned by `@sha256:` | `[VERIFIED]` `verify_provenance.py` |

---

## 2. Memory Safety, `unsafe` Boundaries & Input Validation Audit

### 2.1 C++ Native Engine (`engine/src/`, `include/`)

- **Dangerous C calls scan:** **`0` hits** for `strcpy(`, `sprintf(`, `strcat(`, `system(`, `popen(`, `eval(` across `engine/src/` and `include/`. `[VERIFIED]`
- **GGUF & SafeTensors malformed-input bounds:**
  - `engine/src/zwaan_gguf_shards.cpp` uses `checked_mul_u64` (L32, L277, L289, L293-294, L298) and guards tensor end, absolute offset, padded size, next offset, and aggregate multi-shard sums against integer overflow. `[VERIFIED]`
  - `engine/src/zwaan_gguf_loader.cpp` guards slice file offsets against `IntegerOverflow` (L218, L309). `[VERIFIED]`
  - `engine/src/zwaan_safetensors_loader.cpp` uses `checked_mul_u64` (L41, L479, L484) and validates non-monotonic, overlapping, out-of-bounds offsets and unsupported dtypes fail-closed (no silent quant degradation). `[VERIFIED]`
  - Dedicated malformed-GGUF/loader tests and ASan/UBSan/TSan jobs exist in `ci.yml:276-313` and `nightly.yml:32-77`. Live local sanitizer re-runs belong to `native-exec` / `verifier`.
- **C99 Public ABI (`include/zwaan_engine.h`):** `47/47` unique `zwaan_*` symbols, `ZWAAN_ENGINE_ABI_VERSION = 1u`, zero `llama_`/`ggml_`/`argus_` leakage; strict `cc -std=c99 -Wall -Wextra -Werror` PASS (`tests/cpp/test_zwaan_c99_abi.c`). `[VERIFIED]`

### 2.2 Rust Workspace (`rust/crates/`)

- **`unsafe` inventory:** `188` lines matching `unsafe ` across `rust/crates/`, containing **`114` `unsafe {` blocks** and only **`12` `// SAFETY:` comments** (~10.5% documented). Highest concentration:
  - `zwaan-core/src/engine/ffi.rs` (56 lines), `context.rs` (22), `mod.rs` (20), `model.rs` (14) — C ABI v1 FFI boundary.
  - `zwaan-core/src/hw_discovery/{providers,windows_cpu,mod,isa,macos_cpu,affinity}.rs` (40 combined) — NVML / OS CPU topology / affinity syscalls.
  - `zwaand/src/supervisor.rs` (11), `zwaan-cli/src/process.rs` (7), `zwaand/src/lock.rs` (3), `zwaan-core/src/telemetry/macos.rs` (3), `zwaan-cli/src/tuner/mod.rs` (3).
  - **Finding (Medium / Maintainability):** No obvious memory-safety bug surfaced in this read-only audit, but ~102 `unsafe` blocks lack explicit `// SAFETY:` invariant comments. Recommend adding `#![warn(clippy::undocumented_unsafe_blocks)]` in a dedicated `native-exec` PR (do not weaken CI gates).

### 2.3 `zwaand` Auth, Isolation & Resource Limits

- **Loopback / remote bind enforcement (`rust/crates/zwaan-core/src/config/validate.rs:36-52` & `rust/crates/zwaand/src/auth.rs:76-97`):**
  - Fails closed at **both** startup validation and request middleware when binding non-loopback: requires `allow_remote=true` AND a configured `api_token` of at least 16 characters. `[VERIFIED]`
  - Bearer token parsing rejects empty tokens and embedded ASCII whitespace (`auth.rs:35-45`). `[VERIFIED]`
  - Uses `constant_time_eq` with `std::hint::black_box` (`auth.rs:22-31`). *Minor nuance:* loop iteration count tracks `max(a.len(), b.len())` (discloses upper-bound length only, documented inline). For strict fixed-time comparison, SHA-256-digesting both operands before comparison is an optional hardening improvement.
- **Body & token limits (`rust/crates/zwaand/src/body_limit.rs`):** Enforces `DEFAULT_MAX_BODY_BYTES = 4 MiB` on `POST`/`PUT`/`PATCH` for both `Content-Length` and streaming/chunked bodies (`to_bytes`), and `DEFAULT_MAX_TOKENS_LIMIT = 32_768`. `[VERIFIED]`
- **Concurrency limits (`rust/crates/zwaand/src/api.rs:73,135`):** Bounded queue via `tokio::sync::Semaphore` (`max_queue_depth` validated `1..=64` in `validate.rs:87`). `request_timeout_secs` validated `5..=7200`. `[VERIFIED]`
- **Python SDK (`zwaan/client.py`):** Stdlib-only `urllib.request`; minor note: `base_url` does not restrict URI scheme to `http://`/`https://` (low risk for local client, worth adding scheme validation if ever exposed to untrusted config).

---

## 3. Supply-Chain, Container & Script Security Findings

| Severity | Location | Finding | Disposition |
|---|---|---|---|
| **High** (Operational / Security) | `scripts/rocm_headless_bench.sh:206` | `g6_r3_argus_auto` arm erroneously passed `ARGUS_AUTO=0` and `/health` poll silently fell through after timeout. | **Fixed** on `sprint/z10f-consolidate`. |
| **Medium** | `.github/workflows/nightly.yml:82` | `rocm/dev-ubuntu-24.04:6.3.3-complete` was unpinned (only unpinned workflow container image). | **Fixed** (pinned to `@sha256:7fd3bf47...`). |
| **Medium** | `tools/packaging/build_native_wheel.py:123` | Forbidden staged library check omitted `libnvrtc*`, `libcudnn*`, `libcuda.so*`. | **Fixed** on `sprint/z10f-consolidate`. |
| **Medium** | `docker/Dockerfile.{cpu,cuda,rocm,vulkan}` + `.dockerignore` | (1) Non-root `USER zwaan`, safe default `--host 127.0.0.1 --port 8090` (documents `--host 0.0.0.0 --allow-remote` + `ZWAAN_API_TOKEN`), and `.dockerignore` exclusions (`argus_cache`, `integrations`, `.env*`, `*.pem`, `*.key`) **fixed**; (2) **`Dockerfile.cpu` build + runtime verified** (`uid=999`, loopback `/health` OK, `ZERO_FORBIDDEN_LIBS`); (3) unverified `curl ... https://sh.rustup.rs \| sh` still open; GPU Dockerfiles `NOT_TESTED`. | **Verified (CPU)** / `rustup` SHA pin + GPU Dockerfiles open. |
| **Medium** | `.github/workflows/ci.yml:417`, `publish-pypi.yml:121`, `release-windows.yml:309`, `windows-ci.yml:416` | Unverified installer downloads (`curl ... sh.rustup.rs \| sh` in manylinux containers; `cuda_12.8.0_windows_network.exe` without SHA-256 checksum). | **Open / Recommended** — pin rustup installer SHA-256 / version and verify NVIDIA installer Authenticode or SHA-256 digest in CI. |
| **Low** | `scripts/rocm_headless_bench.sh:242-248` | Remote `ssh` command args (`--model`, `--mtp-model`, `--amdgpu-targets`, `--ctx`, `--long-ctx`) now escaped via `printf -v ... '%q'`. | **Fixed** (follow-up hardening commit). |
| **Low** | `tools/packaging/generate_sbom.py` | CycloneDX `serialNumber` previously hashed `len(rust_packages)` rather than crate versions/checksums. | **Fixed** + `SOURCE_DATE_EPOCH` determinism test added in `--self-test`. |
| **Low** | `LICENSES/` missing at root | `.reuse/LICENSES/` satisfied internal `verify_provenance.py`, not upstream `reuse lint`. | **Fixed** (added verbatim `LICENSES/{Apache-2.0,MIT}.txt`, updated `REUSE.toml`, `MANIFEST.in`, `verify_provenance.py`). |

---

## 4. Build Reproducibility, Signing & Attestation Readiness (Owner-Gated)

### 4.1 Current Live Controls
- **PyPI (`publish-pypi.yml`):** OIDC Trusted Publishing (`id-token: write` scoped strictly to publish jobs, zero `PYPI_API_TOKEN`), PEP 740 / Sigstore `attestations: true` on both `zwaan-inference` and `zwaan-inference-cuda`, pinned `MANYLINUX_IMAGE` digest, strict `twine check`, canonical CPU `libggml-base.so.1` SHA-256 cross-package parity check. `[VERIFIED in YAML]`
- **Windows / macOS (`release-windows.yml`, `release-macos.yml`):** Emit `BUILD_PROVENANCE.json` + `.sha256` sidecars; `rust_bin_artifact.py` enforces manifest provenance verification for reused Windows Rust binaries; macOS tarballs normalize `ti.mtime = 0`; `build_native_wheel.py` uses default fixed `ZipInfo` timestamp `(1980, 1, 1, 0, 0, 0)`. `[VERIFIED in code/YAML]`

### 4.2 Gaps & Staged Owner-Gated Rollout (Not Mutated Without Approval)
1. **GitHub Artifact Attestations (`actions/attest-build-provenance`):** Neither `release-windows.yml`, `release-macos.yml`, nor `publish-pypi.yml` currently invokes `actions/attest-build-provenance` for GitHub Release ZIPs/tarballs/SBOMs. *(Did not fabricate a commit SHA offline — owner must pin the verified 40-char SHA from `actions/attest-build-provenance` when enabling.)* Scoped job permissions needed: `contents: write`, `id-token: write`, `attestations: write`.
2. **Release SBOM Attachment:** Run `SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) python3 tools/packaging/generate_sbom.py --format both --out-dir dist-sbom` during release and upload `sbom.cdx.json` + `sbom.spdx.json` (+ `.sha256`) alongside platform archives.
3. **Signed Tags & Rulesets:** `0/32` tags are currently signed. Require `git tag -s vX.Y.Z` for future releases and apply staged rulesets in `tools/github/config/rulesets.json` replacing live ruleset `29885886`.
4. **Binary Code Signing (Windows Authenticode / Apple Developer ID Notarization):** Remains absent (`build_macos_tarball.py` explicitly disclaims signing/notarization). Requires legal entity/certificate decision (`IP-09`).
5. **CI `cargo-deny` 0.19 Workspace-Path Bug:** Live `cargo-deny 0.19.0` reported `advisories ok, licenses ok, sources ok, bans FAILED` solely from `bug[unresolved-workspace-dependency]` on local path-only `zwaan-core.workspace = true` in `zwaan-cli`/`zwaand` (both `--manifest-path rust/Cargo.toml` and `cwd=rust/`). Keep `wildcards = "deny"` intact; track upstream `cargo-deny` fix or explicit `version` field in a dedicated `rust/` PR. (`cargo-audit 0.22.1` exited `0`, `149` crates vs `1691` advisories; `uvx reuse lint` passed `1149/1149` at `0353a0b`.)

---

## 5. License Compatibility & Legal Escalations

- **Core:** Apache-2.0 (`LICENSE`, `NOTICE`, `REUSE.toml`, `LICENSES/Apache-2.0.txt`). Zero copyleft licenses (`GPL`, `LGPL`, `AGPL`, `SSPL`, `BSL-1.1`, `CC-BY-NC`) permitted in `deny.toml` / `rust/deny.toml` or bundled code.
- **GGML substrate (`1579b025`) & interim `pr33386` patch:** MIT License (compatible with Apache-2.0; full text in `THIRD_PARTY_LICENSES.txt`, `.reuse/LICENSES/MIT.txt`, `LICENSES/MIT.txt`). Zero `libllama` code/libraries bundled in native distributions.
- **Unresolved legal/policy items (preserved from [`counsel-checklist.md`](counsel-checklist.md), `[COUNSEL-NEEDED]`):**
  - `IP-01`: Individual (`Muhammed Emin Çelik`) vs Zwaan Labs entity copyright assignment.
  - `IP-02`: Recording upstream `MrDiyaRoy` PR `#33386` head commit SHA in patch header / MIT attribution sufficiency.
  - `IP-03`: Dynamic `libcudart` linkage & `nvcc` fatbin stubs on shipping CUDA `12.8` Linux wheel and Windows `ggml-cuda.dll` (`NOT_TESTED` locally — repeat `ldd`/`nm`/`dumpbin` audit on release artifacts before GA).
  - `IP-04`: Apache-2.0 §5 vs DCO (`Signed-off-by`) vs CLA.
  - `IP-05`: `Zwaan` / `Zwaan Labs` trademark clearance & nominative fair use.
  - `IP-06`: AI-assisted contribution copyrightability & disclosure retention.
  - `IP-07`: Optional clean-room/AST similarity scan against `shifulegend/project-zero` pre-`ebb87b1` GPL/LGPL `lut_mm` history.
  - `IP-08`: Timestamped archival snapshot of `nootxlm` HF forum post `#14` permission.
  - `IP-09`: Authenticode / Apple Developer ID notarization & GPG/SSH tag signing prior to GA.

---

## 6. Wave 4C Final Reconciliation (`0f5fc9d81063004ca28bd060529245e03fd58dbb`)

Historical sections 1–5 reflect earlier checkpoints (`e5c3b3f`..`0353a0b`, incl. since-removed `pr33386`). Live security, SPDX, SBOM, and ABI state verified at **`0f5fc9d`** (CPU-only, `CUDA_VISIBLE_DEVICES=""`, unmodified GGML `1579b02`, `ggml_patches=0`):

| Check | Exact Output / Status |
| --- | --- |
| `verify_provenance.py --self-test` | **`PASS`** (`live files_checked=1355, negative_cases=7`) |
| `generate_sbom.py --self-test` | **`PASS`** (`rust_pkgs=149, py_runtime_deps=0, ggml_rev=1579b0254527, ggml_patches=0, cdx_sha256=aa1e63bd1e90, spdx_sha256=663e8bae139b`) |
| `uvx reuse --root . lint` | **`1346 / 1346`** REUSE 3.3 compliant (`Apache-2.0, MIT`, `0` bad/obsolete/missing/unused/errors) |
| `cargo-audit` / `cargo-deny` | Binaries **not installed** in `PATH` or `~/.cargo/bin` (advisory DB cached at `~/.cargo/advisory-db/advisory-db-3157b0e258782691`). `git diff c6f5e8c..HEAD -- rust/Cargo.{toml,lock} deny.toml rust/deny.toml` is empty -> carrying prior `cargo-audit 0.22.1` (`EXIT=0`, `149` deps / `1691` advisories, `0` vulns) and known `cargo-deny 0.19.0` `bans` tool bug (`bug[unresolved-workspace-dependency]` on path-only `zwaan-core.workspace = true`). |
| Native ABI & linkage | `libzwaan_native_engine.so`: **`47/47`** `T zwaan_`; `libzwaan_native_ext.so`: **`57/57`** `T zwaan_` (`+6` additive `zwaan_spec_{probe_capabilities,session_*}` symbols). `DT_NEEDED`: **`ZERO_FORBIDDEN_DEPS`** (`libllama`/`libmtmd`/`libgomp`/`libpython`/`liburing`/`argus`/`cuda` absent). Test hooks (`nm -D/-C`): **`NONE`**. |
| Strict C99 ABI tests | `test_zwaan_c99_abi.c` (`-Wall -Wextra -Werror`) **`PASS`** (`impl=zwaan_native backend=cpu devices=0`); `test_zwaan_ext_c99_abi.c` (`-Wall -Wextra -Werror -pedantic`) **`PASS`** (`57/57 symbols, 5/5+ngram ABI_MISMATCH, zero forbidden deps`). |
| `pr33386` / `liburing` supply chain | Zero `pr33386` leftovers in `REUSE.toml`, `NOTICE`, `THIRD_PARTY_LICENSES.txt`, `MANIFEST.in`, `tools/packaging/` (negative guard only in `verify_provenance.py:22,214,427`). `ZWAAN_ENABLE_IO_URING=OFF` default (`engine/CMakeLists.txt:16`); raw `SYS_io_uring_setup` runtime probe, zero `liburing` link dep. |
| Owner-gated items unchanged | `actions/attest-build-provenance` SHA pin, release SBOM attachment, signed tags (`git tag -s`), Authenticode/Apple notarization, and `[COUNSEL-NEEDED]` `IP-01..IP-09` (`IP-02` moot after `pr33386` removal) remain owner/counsel-gated. |
