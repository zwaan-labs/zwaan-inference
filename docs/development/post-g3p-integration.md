# Post-G3-P Integration Procedure (`integration/v3-foundation`)

> **ARCHIVED RUNBOOK (Historical Snapshot).** Completed during the G3-P / `v0.1.0-alpha.1` integration cycle; preserved for provenance only.

This runbook defines the exact procedure for combining `faz0/engine-pivot` (once G3-P finishes) with `oss/zwaan-foundation` before opening the `main` pull request and activating GitHub rulesets.

## Current Branch Topology (Pre-Integration Baseline)

| Branch | Role | Expected Base |
| --- | --- | --- |
| `main` | Stable `v2.6.0` baseline (`3877de5`) | Protected after `ci-gate` green |
| `faz0/engine-pivot` | G0–G3 native engine + active G3-P performance sprint | `main` (`3877de5`) |
| `oss/zwaan-foundation` | Zwaan rebranding, C99 `zwaan_engine.h`, Rust `zwaan`/`zwaand`, Python SDK, docs, CI, PR policy, GitHub admin tooling | `faz0/engine-pivot` (`159b91b`) |

## Step-by-Step Integration Sequence

### 1. Confirm G3-P Completion & Clean Working Tree

Ensure all G3-P commits and measurement reports are committed on `faz0/engine-pivot` and `git status --short` is clean.

### 2. Create Isolated Integration Branch

Do not merge or rebase directly onto `faz0/engine-pivot` or `main`:

```bash
git checkout -b integration/v3-foundation faz0/engine-pivot
git merge --no-ff oss/zwaan-foundation
```

### 3. Expected Conflict & Compatibility Resolution

- **Zero expected conflicts in `rust/`:** G3-P does not touch `rust/`; `cargo fmt`, full `clippy --workspace --all-targets`, and `zwaan`/`zwaand` binaries merge cleanly.
- **Single likely merge touchpoint (`engine/CMakeLists.txt`):** If G3-P added new `.cpp` sources to `argus_native_runtime` or `argus_native_core`, add those exact source paths to `zwaan_native_runtime_objs` or `zwaan_native_core_objs` so both canonical `libzwaan_native_*` and legacy `libargus_native_*` targets include them.
- **Benchmark scripts (`tools/bench/*`, `tools/diff_diag/*`):** Existing scripts referencing `libargus_native_engine.so` remain compatible because `ZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON` builds both target sets from shared object libraries.
- **README performance table sync:** Update the `Qwen2.5-0.5B-Instruct` native vs. vanilla `llama.cpp` table in `README.md` and `README_TR.md` with the final verified G3-P JSON measurements (keeping cold/warm and native/patched/vanilla strictly separated).

### 4. Full Local Verification Gate (Before Push)

```bash
# Rust strict CI checks
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace

# Python hygiene, SDK, PR policy, and CI workflow tests
python3 -m pytest -q tests/test_import_hygiene.py tests/test_python_client.py tests/test_pr_policy.py tests/test_ci_workflows.py

# Native-only build independence (ZERO libllama)
cmake -S engine -B /tmp/zwaan-int-native \
  -DCMAKE_BUILD_TYPE=Release \
  -DZWAAN_BUILD_REFERENCE=OFF \
  -DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF \
  -DZWAAN_GGML_INCLUDE_DIR="$GGML_SRC/include" \
  -DZWAAN_GGML_LIB_DIR="$GGML_BUILD/bin" \
  -DZWAAN_OUTPUT_DIR=/tmp/zwaan-int-native-out
cmake --build /tmp/zwaan-int-native -j4
readelf -d /tmp/zwaan-int-native-out/libzwaan_native_*.so | grep -i llama && exit 1 || true
cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o /tmp/test_zwaan_c99_abi
LD_LIBRARY_PATH="/tmp/zwaan-int-native-out:$GGML_BUILD/bin:/opt/cuda/lib64" /tmp/test_zwaan_c99_abi /tmp/zwaan-int-native-out/libzwaan_native_engine.so

# G3-P paired regression gate (after full build with reference libs)
# Re-run G3-P differential and benchmark verification scripts on integration/v3-foundation.
```

### 5. Push, Pull Request & Post-Merge Ruleset Activation

1. Push `integration/v3-foundation` to `origin` (`https://github.com/zwaan-labs/zwaan-inference.git`).
2. Open a Pull Request targeting `main` and verify all GitHub Actions jobs in `ci.yml` — including `native-independence` and `ci-gate` — pass on hosted runners.
3. Merge to `main` (this also resolves the live `zwaan-labs/.github/CONTRIBUTING.md` link to `zwaan-labs/zwaan-inference/blob/main/CONTRIBUTING.md`).
4. Confirm `ci-gate` succeeds on `main`, then activate branch and tag protection:
   ```bash
   python3 tools/github/configure_rulesets.py --repo zwaan-labs/zwaan-inference --apply
   ```
5. Remove the temporary `scratch/wt-oss-zwaan-foundation` worktree once merged.
