# Testing Guide

## 1. Rust Control Plane & Daemon Tests

```bash
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --lib --bins -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace
```

Live model integration tests (`tests/native_engine_live.rs` and `tests/inprocess_integration.rs`) require built shared libraries (`ZWAAN_NATIVE_ENGINE_LIB` / `ZWAAN_ENGINE_LIB`) and local GGUF fixtures, and are explicitly `#[ignore]`d in default workspace runs. Select them with `--ignored` when fixtures are present:

```bash
ZWAAN_BACKEND_DIR="$GGML_LIB_DIR" LD_LIBRARY_PATH="$NATIVE_OUT:$GGML_LIB_DIR" \
  ZWAAN_NATIVE_ENGINE_LIB="$NATIVE_OUT/libzwaan_native_engine.so" \
  ZWAAN_G3_NATIVE_MODEL=/path/to/qwen2.5-0.5b-instruct-q4_0.gguf ZWAAN_G3_NATIVE_NGL=0 \
  cargo test --locked --manifest-path rust/Cargo.toml -p zwaan-core --test native_engine_live \
    -- g3_native_engine_end_to_end_zero_libllama --exact --ignored
```

The CI workflow's manual `native_model_validation` input runs the pinned GGUF CPU matrix and the live Rust test. It verifies the model SHA256 before either run. Reference model tests use `ZWAAN_LIVE_MODEL` and the built reference engine. Select those tests explicitly when their fixtures are available.

## 2. Python SDK & Packaging Hygiene Tests

```bash
python3 -m pytest -q tests/test_import_hygiene.py tests/test_python_client.py tests/test_pr_policy.py
```

These verify:
- Zero heavy third-party imports (`torch`, `numpy`, `fastapi`, etc.) when importing `zwaan`
- Clean `zwaan-inference` packaging (`zwaan` only, aligned `pyproject.toml` / `zwaan.__version__`, zero legacy `argus_cache` Python shim)
- Loopback JSON/SSE client parsing and error handling
- Sync between CI `LLAMA_CPP_REV` and `integrations/llama.cpp/README.md`
- CI workflow security invariants (SHA pinning, OIDC Trusted Publishing in `publish-pypi.yml`) and PR policy edge cases

## 3. Public C99 ABI & Native Independence Tests

Strict C99 header validation (zero `llama_*`/`ggml_*`/`argus_*` leakage):

```bash
cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o /tmp/test_zwaan_c99_abi
/tmp/test_zwaan_c99_abi
```

With a built native-only library (`-DZWAAN_BUILD_REFERENCE=OFF`):

```bash
LD_LIBRARY_PATH=/path/to/native-out:/path/to/ggml /tmp/test_zwaan_c99_abi /path/to/native-out/libzwaan_native_engine.so
```

Verify zero `libllama` dependency:

```bash
readelf -d /path/to/native-out/libzwaan_native_*.so | grep NEEDED
nm -D /path/to/native-out/libzwaan_native_*.so | grep -i llama || echo "OK: zero llama"
```

## 4. C++ Unit & Differential Suites

Standalone C++ tests live under `tests/cpp/` (loader corruption/overflow tests, buffer pool tests, admission tests, hardware dedup tests, and G3 differential verifiers). See [`docs/measurements/g3-native-inference/g3-final-report.md`](../measurements/g3-native-inference/g3-final-report.md) for differential test invocation details.

## 5. Shared validation CLI

Run the same checks against a source build, a candidate wheel, or an exact public PyPI version. Omit `--model` for installation and backend discovery only. Use a trusted local Qwen2 GGUF for model checks and pass the revision, expected SHA256 and weight format. The runner does not download model files.

```bash
# CPU source build from the repository's native-only build instructions.
ZWAAN_BACKEND_DIR="$GGML_LIB_DIR" LD_LIBRARY_PATH="$NATIVE_OUT:$GGML_LIB_DIR" \
  python tools/validation/run.py --library "$NATIVE_OUT/libzwaan_native_engine.so" \
  --artifact-revision "$(git rev-parse HEAD)" --no-flash-attn --out source.json

# Candidate CPU wheel and pinned public CUDA installation.
python tools/validation/run.py --wheel dist-wheel/zwaan_inference-*.whl --out wheel.json
python tools/validation/run.py --pypi 0.1.0a4 --backend cuda --plugin-cycle \
  --artifact-revision <main-commit-sha> --out cuda.json
```

CUDA requires a visible NVIDIA device and the corresponding loaded GGML CUDA device. Supply `--pci` when multiple GPUs are visible. Candidate CUDA validation accepts `--wheel`, `--cuda-wheel`, and `--plugin-cycle`, with a compatible system CUDA runtime. PyPI CUDA validation installs the plugin dependencies and checks CPU recovery in a fresh process after uninstall. Hosted CI stores the source and candidate wheel smoke reports as job artifacts. Model scenarios there remain `NOT_TESTED` until a pinned fixture is supplied.

Cold and warm paths share one logical prompt. The runner reads the actual KV watermark before evaluating the suffix. It checks greedy IDs and reports bit-exact logits separately from the absolute-logit and cold-token log-probability gates. Subsequent decode steps are teacher-forced with the cold token IDs, so a divergent early sample cannot hide the numerical source of later divergence. To hold prefill shapes constant, align the prefix and cold/incremental microbatch limits, for example `--prefix-tokens 64 --cold-chunk-tokens 64 --chunk-tokens 64`. The fault lane uses a same-length stale prefix and must trip the same comparison. It also tests reset, deliberate partial-append failure and rollback, and cancellation before launch. Use `--kv f16`, `--kv q8_0`, or `--kv q4_0` separately. `Q4_0` remains experimental.

Outcomes and exit codes are `PASS` (0), `FAIL` (1), `INFRASTRUCTURE_ERROR` (2), `SKIP` (3) and `NOT_TESTED` (4).

### Google Colab CLI

```bash
session_dir="/run/user/$(id -u)"
test -S "$session_dir/bus" &&
  XDG_RUNTIME_DIR="$session_dir" DBUS_SESSION_BUS_ADDRESS="unix:path=$session_dir/bus" \
    uvx --offline --from google-colab-cli colab --auth=oauth2 sessions
```

Colab validation rules:
- Use `tools/validation/colab.py --session <name> --transport-timeout 1200 --io-timeout 60 --exec-timeout 35 --heartbeat-timeout 180 --retries 3 --out <report.json> -- ...` (always-on detached execution with process-group kill on timeout, remote worker SHA256 verification before launch, atomic `.hb` heartbeat polling, `.done` `report_sha256` verification, and `--resume <state.json>` recovery across WebSocket drops; falls back to `uvx --offline --from google-colab-cli colab` when `colab` is not on `PATH`).
- Split expensive boundary sweeps on slow 2-vCPU Colab hosts using `test_zwaan_z2_boundary <model> <out.json> --gpu-only` or `--cpu-only` (mutually exclusive; returns `2` if combined or if `--gpu-only` sees no GPU).
- **Keep PyPI/wheel and source validation strictly isolated:** never allow source-built `libzwaan_*` libraries or custom `LD_LIBRARY_PATH`/`ZWAAN_BACKEND_DIR` to mask or contaminate `--pypi` or `--wheel` tests. Report published-wheel compatibility and source-build compatibility separately, and preserve initial environment/venv failures (`INFRASTRUCTURE_ERROR`) alongside root-cause fixes.
- **Identical gates across hardware:** reuse verified model SHA256s, prompts, seeds, and diagnostic tolerances (`0.2` logit / `0.05` log-prob) across all accelerators; discover GPU arch, driver, CUDA version, and free VRAM dynamically; mark unexecuted accelerators `NOT_TESTED`.
- **Compute efficiency:** cache verified GGUF weights and builds keyed by `(git_sha, compiler, cuda_version, sm_arch, build_flags)` where safe, run local and remote workloads concurrently, download reports/logs locally before termination, and always release GPU sessions (`colab stop -s <name>`) once evidence is collected.

See the [Z0.1 CUDA investigation](z01-cuda-numerics.md) for the fixed-token matrix, kernel traces, operator oracle and validation policy.
