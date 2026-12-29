# Z10-B.5 Security, IP Protection, License Integrity & Artifact Provenance Report

- **Branch / Worktree:** `sprint/z10b-security-provenance` (`scratch/wt-zwaan-z10b-security`)
- **Base Commit:** `origin/main` @ `b9894d9c72d5bb536492a3b91015d87205f4bf1c`
- **Decision Scope:** `D-07`, `Z10B-41`, `Z10B-42`, and `Z10B-38` readiness audit
- **Hard Guardrails Honored:** `LICENSE` untouched (read-only audit); Apache-2.0 core preserved; zero unilateral license/ownership/ruleset/signing/legal-action changes; zero new runtime dependencies; release workflows (`publish-pypi.yml`, `release-macos.yml`, `release-windows.yml`) untouched; `include/zwaan_engine.h`, `pyproject.toml`, `rust/Cargo.{toml,lock}`, `CHANGELOG.md`, `docs/releases/` untouched.

---

## 1. Live Audit Metrics (`b9894d9c`)

| Metric | Value | Source / Verification |
|---|---|---|
| Total commits / signature status (`%G?`) | `553` commits: `291 G` (good), `14 E` (unverifiable key locally), `248 N` (unsigned) | `git rev-list --count HEAD`, `git log --format='%G?'` |
| Git tags / annotated / signed | `32` total (`30` `v*`, `2` `archive/*`), `27` annotated, **`0` signed** | `git for-each-ref refs/tags` |
| Tracked code files (`engine/`, `include/`, `rust/crates/`, `zwaan/`, `tools/`, `tests/`, `argus_cache/`) | `383` files (`0` per-file `SPDX-License-Identifier` headers prior to B.5; `100%` covered via `REUSE.toml`) | `git ls-files`, `verify_provenance.py` |
| `rust/Cargo.lock` packages | `149` (`3` workspace crates + `146` `crates.io`, `0` non-crates.io) | `tomllib` parse |
| Python runtime dependencies | **`0`** (`dependencies = []`) | `pyproject.toml` |
| Interim CPU patch SHA-256 | `9b1f8482839d0d8ec8a4fde5467b59a4d9e6818dd2c781d7bf3937d08be94fdb` (`engine/patches/ggml-cpu-q40-repack-pr33386.patch`) | `sha256sum` |
| Reference oracle patch SHA-256 | `8fbb1280b88efb3a9d1bf24b4f58478459992e6ba00d4d4be891866185a97acf` (`integrations/llama.cpp/argus.patch`) | `sha256sum` |
| Secret / private-key regex hits | **`0`** across tracked text files | `verify_provenance.py` |
| External telemetry/analytics SDK hits | **`0`** in `engine/`, `include/`, `rust/`, `zwaan/`, `tools/` | `verify_provenance.py` |

---

## 2. Deliverables Completed in Z10-B.5

1. **`NOTICE`** (new) — Apache-2.0 §4(d) attribution compendium covering Zwaan Inference (`Copyright 2026 Muhammed Emin Çelik`), GGML/`llama.cpp` `1579b02` (MIT), interim `pr33386` patch (MIT, `MrDiyaRoy`, SHA-256 + 3 local modifications disclosed), Rust 146 crates.io deps, zero Python runtime deps, CUDA/reference exclusion boundaries, community attributions (`nootxlm` protocol + `D-11` sequence-aware resource management credit, Benny Labs, Shifu/`project-zero` MIT + `lut_mm` GPL/LGPL exclusion, `@Alias4D`), and Apache-2.0 §6 trademarks notice.
2. **`REUSE.toml` + `.reuse/LICENSES/{Apache-2.0,MIT}.txt`** (new) — 100% tracked-file SPDX/REUSE v3.3 metadata coverage without rewriting hundreds of unrelated source files. *(Honest tooling note: `.reuse/LICENSES/` keeps all files inside B.5 owned paths rather than creating a new root `LICENSES/` directory. Running upstream `reuse lint` directly would expect root `LICENSES/` in a future maintainer-approved PR; stdlib `verify_provenance.py` verifies both `.reuse/LICENSES/` and `LICENSES/`.)*
3. **`deny.toml`** (new) — Root `cargo-deny` policy aligned 100% with `rust/deny.toml` (8 permissive licenses, `wildcards = "deny"`, `unknown-registry = "deny"`, `unknown-git = "deny"`, `ignore = []`).
4. **`SECURITY.md`** (updated) — Fixed stale `v3.0.0` drift to `0.1.0` line (`0.1.0-beta.5` / PyPI `0.1.0b5`), added supported-versions table, documented SBOM/provenance verification commands, and preserved existing disclosure contact & PVR pending-activation notice.
5. **`MANIFEST.in`** (updated) — Added `NOTICE`, `REUSE.toml`, `SECURITY.md`, `deny.toml`, `.reuse/LICENSES/*.txt`, `engine/patches/ggml-cpu-q40-repack-pr33386.patch`, `scripts/build_backend.sh`, and `tools/packaging/*.{py,cmd,json}` while keeping all legacy exclusions (`argus_cache`, `integrations`, `argus_engine.h`, `argus_abi_compat.cpp`, `llama_ref_*`, `test_native_libargus.py`) intact.
6. **`.github/workflows/ci.yml`** (additive only) —
   - Added `verify_provenance.py`, `verify_provenance.py --self-test`, and `generate_sbom.py --self-test` to `c99-abi-and-docs` (executes on **every** PR including docs-only).
   - Added SHA-pinned `taiki-e/install-action@4fead11d320dd82fe0017341561c0da863a5896b # v2` (`tool: cargo-deny`) + `cargo deny --manifest-path rust/Cargo.toml --config deny.toml check licenses advisories bans sources` to `rust-ci`.
   - Zero changes to `ci-gate`, `permissions`, `LLAMA_CPP_REV`, `MANYLINUX_IMAGE`, or release workflows.
7. **`tools/packaging/generate_sbom.py`** (new, stdlib-only) — Reproducible CycloneDX 1.5 and SPDX 2.3 JSON generator covering `Cargo.lock` (149 entries), `pyproject.toml` (0 runtime deps + optional groups), `LLAMA_CPP_REV` (`1579b025...`), interim `pr33386` patch SHA-256, and excluded `argus.patch` metadata. Deterministic timestamp via `SOURCE_DATE_EPOCH` or `HEAD` commit timestamp (`--self-test`, `--check`).
8. **`tools/packaging/verify_provenance.py`** (new, stdlib-only) — Fail-closed checker covering REUSE/SPDX coverage, license texts, `NOTICE` attribution tokens + `pr33386` SHA-256, `MANIFEST.in` completeness + legacy exclusions, `SECURITY.md` version sync, `deny.toml` / `rust/deny.toml` parity, Docker `FROM @sha256:` pinning, and secret/telemetry scans (`--self-test` runs 6 negative cases).
9. **`docker/Dockerfile.{cpu,cuda,rocm,vulkan}`** (digest-pinned) — See Section 3.
10. **Security Docs:** [`counsel-checklist.md`](counsel-checklist.md) (`Z10B-42`), [`g5-legacy-retirement-audit.md`](g5-legacy-retirement-audit.md) (`Z10B-38`), and this report.

---

## 3. Docker Base Image Digest Pins

| Dockerfile | Base Tag | Pinned Immutable Digest | Verification Source | Local Build Status |
|---|---|---|---|---|
| `docker/Dockerfile.cpu` | `ubuntu:24.04` | `sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09` | Docker Hub API v2 (`application/vnd.oci.image.index.v1+json`, multi-arch) *(local daemon cache holds older 4-week-old `sha256:168a88cc...`)* | `NOT_TESTED` in B.5 |
| `docker/Dockerfile.vulkan` | `ubuntu:24.04` | `sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09` | Same Docker Hub OCI multi-arch index | `NOT_TESTED` in B.5 |
| `docker/Dockerfile.cuda` (builder) | `nvidia/cuda:12.6.3-devel-ubuntu24.04` | `sha256:392c0df7b577ecae17a17f6ba7f2009c217bb4422f8431c053ae9af61a8c148a` | Matches **both** local Docker `RepoDigests` and Docker Hub manifest list (`amd64`+`arm64`) | `NOT_TESTED` in B.5 |
| `docker/Dockerfile.cuda` (runtime) | `nvidia/cuda:12.6.3-runtime-ubuntu24.04` | `sha256:92906d87596d638d35015c6353053121bd299d25943b875763321653884ba924` | Matches **both** local Docker `RepoDigests` and Docker Hub manifest list (`amd64`+`arm64`) | `NOT_TESTED` in B.5 |
| `docker/Dockerfile.rocm` | `rocm/dev-ubuntu-24.04:6.3.3-complete` | `sha256:7fd3bf472eb53e1c45301e727641086a5273020ed8ce748edb6bbb1fad7d2bd6` | Docker Hub API v2 (`application/vnd.docker.container.image.v1+json`, `linux/amd64`; not cached locally) | `NOT_TESTED` in B.5 |

*Note:* `docker/Dockerfile.cuda` remains on CUDA `12.6.3` (release CI uses `12.8`) — intentionally unchanged in B.5 to keep scope strictly to digest pinning.

---

## 4. Sigstore / `actions/attest-build-provenance` Readiness Plan (Maintainer-Gated)

Release workflows (`publish-pypi.yml`, `release-windows.yml`, `release-macos.yml`) were intentionally **not** modified in B.5.

- **Already live:** PyPI Trusted Publishing OIDC (`id-token: write`, zero `PYPI_API_TOKEN`) with PEP 740 / Sigstore `attestations: true` on `zwaan-inference` and `zwaan-inference-cuda`; `BUILD_PROVENANCE.json` + `.sha256` sidecars on Windows ZIPs and macOS tarballs; `100%` SHA-pinned GitHub Actions.
- **Ready to wire when maintainer approves RC/GA release-workflow PR:**
  1. Add a least-privilege step (SHA-pinned `actions/attest-build-provenance`) to `upload-release-assets` jobs in `release-windows.yml` and `release-macos.yml` (plus optional non-PyPI wheel/SBOM attachments in `publish-pypi.yml`), with job-scoped permissions only:
     ```yaml
     permissions:
       contents: write      # release upload only
       id-token: write      # Sigstore OIDC
       attestations: write  # GitHub artifact attestations
     ```
  2. Emit and attach `sbom.cdx.json` + `sbom.spdx.json` via `python3 tools/packaging/generate_sbom.py --format both --out-dir dist-sbom` using `SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)`.
  3. Require GPG/SSH-signed annotated release tags (`git tag -s vX.Y.Z`) and maintainer application of the staged split tag rulesets in `tools/github/config/rulesets.json` (`protect-release-tags-immutable` zero-bypass vs. `protect-release-tags-creation`, replacing live ruleset `29885886`).

---

## 5. Free Engine, Paid Expertise Alignment

- Core engine stays Apache-2.0, unrestricted, zero license keys, zero paywalls, zero telemetry/phone-home (`0` external telemetry SDKs detected).
- Commercial services/support/enterprise add-ons (if launched later) remain cleanly separated across repository/package/C99 ABI (`include/zwaan_engine.h`) or OpenAI HTTP/SSE boundaries.
- Zero unilateral license, ownership, pricing, ruleset, signing, or legal-enforcement changes executed.

---

## 6. Local Verification Status

| Check | Status | Evidence |
|---|---|---|
| `python3 tools/packaging/verify_provenance.py` | `PASS` | `7/7` checks passed, `files_checked=929`, `errors=0` |
| `python3 tools/packaging/verify_provenance.py --self-test` | `PASS` | Live check + `negative_cases=6` all caught |
| `python3 tools/packaging/generate_sbom.py --self-test` + `--check` | `PASS` | Deterministic for a given `HEAD` commit timestamp (pin `SOURCE_DATE_EPOCH=<epoch>` for cross-commit identical digests). At `b9894d9c` (pre-commit): `rust_pkgs=149`, `py_runtime_deps=0`, `ggml_rev=1579b0254527`, `pr33386_sha256=9b1f8482839d`, `cdx_sha256=a756910be266...`, `spdx_sha256=c87a4ee4f431...`; at `e61f554f`: `cdx=069988c3ea7d...`, `spdx=fe8183b7e01d...` (verifier `#17`). Follow-up changes CycloneDX `argus.patch` license to SPDX expression `"Apache-2.0 AND MIT"`. |
| `pytest tests/test_ci_workflows.py tests/test_import_hygiene.py tests/test_pr_policy.py tests/test_gpu_impact.py` | `PASS` | `94 passed, 1 skipped` (`3.37s`) |
| PyYAML parse of `.github/**/*.yml` | `PASS` | `31` YAML files parsed cleanly (`PyYAML 6.0.5`) |
| `tomllib` parse of `deny.toml` & `REUSE.toml` | `PASS` | Both valid TOML |
| `cargo-deny` | `NOT_TESTED` locally | Binary not installed in sandbox (`ci.yml` + `nightly.yml` run it on GitHub runners) |
| `reuse` / `syft` / `cosign` / `ruff` | `NOT_TESTED` locally | Binaries not installed in sandbox |
| Docker container builds (`cpu`/`cuda`/`rocm`/`vulkan`) | `NOT_TESTED` in B.5 | Digest pins verified only; no image pulls/builds run |
| CUDA `12.8` wheel / Windows `ggml-cuda.dll` `cudart` audit | `NOT_TESTED` locally | Only local CUDA `13.5.79` `libggml-cuda.so` present and audited |
