# macOS ARM64 Runner Resilience & Deployment Target Guide

## Overview

Both `.github/workflows/macos-ci.yml` and `.github/workflows/release-macos.yml` support configurable GitHub-hosted ARM64 runner selection with an Ubuntu allowlist preflight (`resolve-macos-runner`) executed **before** any macOS job is scheduled.

- **Default:** `macos-15` (unchanged until alternative runners show consistent low-contention acquisition).
- **Allowlist (standard free tier on public repos only):** `macos-15`, `macos-26`, `xcode-27`.
- **Rejected fail-closed:** paid larger runners (`-large`, `-xlarge`), retired labels (`macos-13`, `macos-14`), `macos-latest`, `macos-15-intel`, `self-hosted`, JSON arrays, whitespace-padded strings, and shell metacharacters.
- **Precedence:** `workflow_dispatch` input `arm64_runner` (when non-empty and not `default`) → repository variable `vars.MACOS_ARM64_RUNNER` → `'macos-15'`.
- **Gates preserved:** `macos-ci-gate` requires `resolve-macos-runner == success`, `macos-native == success`, and `macos-parity-compare == success`. `release-macos.yml`'s `upload-release-assets` depends on `build-macos` (which depends on `resolve-macos-runner`), so an invalid runner label fails on Ubuntu and uploads zero partial assets.

## Outage-Switch Procedure

1. Go to **GitHub → Settings → Secrets and variables → Actions → Variables**.
2. Set or update repository variable **`MACOS_ARM64_RUNNER`** to `xcode-27` (or `macos-26`).
3. **Trigger a fresh workflow run** rather than relying solely on `gh run rerun`:
   - GitHub documents `vars` as evaluated at execution time, but reruns reuse the original run context/ref and can observe snapshotted or stale configuration values in practice (especially across reusable/complex flows).
   - **CI check:** dispatch fresh via:
     ```bash
     gh workflow run macos-ci.yml --repo zwaan-labs/zwaan-inference --ref <branch>
     # Or one-shot override without changing the repo variable:
     gh workflow run macos-ci.yml --repo zwaan-labs/zwaan-inference --ref <branch> -f arm64_runner=xcode-27
     ```
   - **Release dry-run / rebuild:**
     ```bash
     gh workflow run release-macos.yml --repo zwaan-labs/zwaan-inference --ref <tag-or-main> -f arm64_runner=xcode-27
     ```
   - **PR push runs:** push an empty commit or re-open/update the PR after changing `MACOS_ARM64_RUNNER`.
4. To return to the default image after the outage clears, delete `MACOS_ARM64_RUNNER` (or set it back to `macos-15`).

## Deployment Target & ABI Guarantees

- Both workflows export **`MACOS_DEPLOYMENT_TARGET: "13.3"`** (CMake `-DCMAKE_OSX_DEPLOYMENT_TARGET`) and **`MACOSX_DEPLOYMENT_TARGET: "13.3"`** (Rust `rustc`, `cc`, and C/C++ build scripts). Previously only `MACOS_DEPLOYMENT_TARGET` was set, leaving Rust executables (`zwaan`, `zwaand`) on the runner SDK default.
- `tools/packaging/build_macos_tarball.py::audit_macho()` parses `otool -l` (`LC_BUILD_VERSION` `minos`, fallback `LC_VERSION_MIN_MACOSX` `version`) for every packaged binary and library (`zwaan`, `zwaand`, `libzwaan_native_*.dylib`, `libggml*.dylib`, `libggml*.so`), records `"minos"` in `BUILD_PROVENANCE.json`, and **fails closed** if `minos` is missing or exceeds `--deployment-target`.
- All 47 `zwaan_*` C ABI export checks, zero-`libllama`/zero-Metal-in-core `otool -L` checks, and CPU/Metal tarball packaging remain enforced.
- **Physical Metal status:** unchanged. Hosted paravirtual GPUs continue to fail `#71` (`GGML_OP_FLASH_ATTN_EXT` requires `has_simdgroup_mm`). Issue `#71` remains open; physical Apple Silicon and Intel Metal validation remain `HW_PENDING`.

## Rust Cache Compatibility Across Images

- `Swatinem/rust-cache` keys use `macos-${{ matrix.arch }}` (resolving to `Darwin-arm64-...`), not the runner image name.
- Live probe `51311280440` (`xcode-27`, macOS `27.0.1` / Xcode `27.1` / clang `21.0.0` / SDK `27.0`) restored `v0-rust-macos-arm64-macos-native-Darwin-arm64-5711143c-03013eef` (`full match: true`, `8s`, `save-if: false`) and produced numerical parity identical to `macos-15` to 6 decimal places.

## Measured Baseline (`2026-12-23`, public repo free tier)

| Image | Run | Status | Queue latency | Execution | Environment |
| --- | --- | --- | --- | --- | --- |
| `macos-15` | `51272809739` (PR #79) | `success` | `5s` | `8m 53s` | macOS `15.8.3`, Xcode `16.4`, clang `17.0.0`, SDK `15.5` |
| `macos-15` | `51288092901` (`main`, att 1–3) | `cancelled` ×3 | `15m 02s` ×3 | `0s` | `runner_name: ""` (zero competing repo macOS jobs) |
| `macos-26` | `51307541551` (probe) | `cancelled` | `20m 11s` | `0s` | `runner_name: ""` (`macos-15-intel` acquired in `4s`) |
| `xcode-27` | `51311280440` (probe) | `success` | `10m 55s`\* | `9m 05s` | macOS `27.0.1`, Xcode `27.1`, clang `21.0.0`, SDK `27.0` |

*\*Queued behind concurrent `sprint/z5.2-core-stabilization` run `51309753703` (`~2` concurrent macOS jobs observed overlapping).*

GitHub lifecycle dates: `macos-26` became `macos-latest` on `2026-06-15`; `macos-15` deprecates `2027-08-02` and retires `2027-11-29`.

## Redundant Tag-Triggered macOS Jobs (Investigation — No Change Made)

During `v0.1.0-beta.4`, pushing tag `v0.1.0-beta.4` triggered **`macos-ci.yml`** (`tags: ["v*"]`, run `51263637572`) at the exact same minute as publishing the release triggered **`release-macos.yml`** (`release: [published]`, run `51263652472`). Both compete for the repo's limited concurrent macOS runners:
- `release-macos.yml` builds CPU + Metal tarballs and runs `47`-symbol ABI, `test_zwaan_c99_abi`, `test_posix_platform`, and `audit_macho`.
- `macos-ci.yml` additionally runs full Rust `fmt`/`clippy`/tests, Python tests, `Qwen2.5-0.5B` inference + `fa=true`/`false` dumps, `validate-macos.sh`, Unicode+space relocation smoke tests, and Linux GCC cross-platform parity.

Recommended future dedup (without dropping coverage): sequence release publication after `macos-ci` passes on the tag SHA, or trigger `release-macos` via `workflow_run` on successful `macos-ci` completion for release tags so the two workflows never race for the same `~2` macOS runner slots.
