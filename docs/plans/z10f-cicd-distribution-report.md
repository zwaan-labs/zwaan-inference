# Z10-Final F9 CI/CD & Distribution Readiness Report

- **Branch / Worktree:** `sprint/z10f-consolidate` (`scratch/wt-zwaan-z10f-consolidate`)
- **Evaluated Integrated Commit:** `0353a0bcdc92169332eeff2f81dcca969182c2fa` (prior gates: `fe29703`, `c27d79f`, `5031112`, `c6f5e8c`, `17ff7fc`, initial pass `e5c3b3f`)
- **Hard Guardrails Honored:** Zero CI gates weakened; zero version bumps (`pyproject.toml`, `rust/Cargo.toml` read-only); zero PyPI/GitHub publishes, tags, or remote mutations; zero fabricated GPU/platform passes.

---

## 1. Platform & Backend CI/CD Verification Matrix (Honest Separation)

All **17** workflows under `.github/workflows/` (incl. opt-in `cuda-sharded-build.yml`) pin `uses:` actions to immutable 40-char commit SHAs and pin all container `image:` references to immutable `@sha256:` digests.

| Workflow | OS / Arch | Backend | What Actually Runs | Verification Class | Notes / Gaps |
|---|---|---|---|---|---|
| `ci.yml` (`python-packaging`, `c99-abi-and-docs`, `rust-ci`, `native-independence`, `native-wheel-linux`) | Linux x86_64 (`ubuntu-latest` + `manylinux_2_28`) | **CPU** (native, zero `libllama`) | `pytest`, `build` + `twine --strict`, clean venv install, C99 ABI (`47/47`), `verify_provenance.py`, `generate_sbom.py --self-test`, `cargo fmt`/`clippy`/`deny`/`test`, ASan/UBSan/TSan `expert_cache`, `manylinux_2_28` wheel + `NativeEngine` smoke, zero-Python `zwaan`/`zwaand` smoke | **Compilation + Synthetic + Physical CPU execution** (pinned Qwen2.5-0.5B model gated behind `workflow_dispatch` `native_model_validation`) | `bash -n` expanded from 3 scripts to `scripts/*.sh` (7/7). `EC_PROD_SRCS` at L301 synced with all `68` `engine/CMakeLists.txt` core+runtime `.cpp` files (`+18` Z10-Final TUs) and locked by `test_sanitizer_source_lists_stay_synced_with_engine_cmake`. |
| `ci.yml` (`llama-cpp-patch-build`, `vulkan-compile`) | Linux x86_64 | **Reference CPU / Vulkan** (`argus.patch`) | Builds **reference** `llama-server` with `argus.patch` + K1/AMTP tests (`llama-cpp-patch-build`); `-DGGML_VULKAN=ON` compile-only (`vulkan-compile`) | **Compilation only** (Vulkan); **Reference oracle** (CPU) | Does **not** compile native `libzwaan_native_engine.so` with Vulkan; zero physical Vulkan GPU execution on hosted runners. |
| `ci.yml` (`dependency-review`, `ci-gate`) | Linux | Policy | `dependency-review-action` (`fail-on-severity: high`), aggregate fail-closed `ci-gate` | **Policy gate** | Unchanged / unweakened. |
| `nightly.yml` (`rust-security-audit`, `native-loader-sanitizers`, `rocm-compile-only`) | Linux x86_64 | **CPU** (native ASan/UBSan) / **ROCm** (`gfx942;gfx1100` ref) | `cargo audit` + `cargo deny`, native GGUF loader + paged KV ASan/UBSan, reference `llama-server` ROCm HIP compile-only | **Synthetic/Sanitizer** (CPU); **Compilation only** (ROCm) | Fixed unpinned `rocm/dev-ubuntu-24.04:6.3.3-complete` image → `@sha256:7fd3bf47...`. No physical AMD GPU on hosted runners. |
| `windows-ci.yml` (`windows-cpu`, `windows-cuda-dryrun`, `linux-cpu-golden`, `windows-cuda-warm-verify`) | Windows x86_64 (`windows-2022`) + Linux x86_64 | **CPU** / **CUDA 12.8** | MSVC CPU build + `47/47` exports + C99 `LoadLibraryExW` + Win32 platform + `expert_cache` + `cargo test` + CPU ZIP; CUDA 12.8 compile-only substrate + dry-run ZIP; Linux pure-CPU golden Qwen2.5-0.5B | **Physical CPU** (Win + Linux); **Compilation only** (Win CUDA) | **Aligned (`#7a`):** `linux-cpu-golden` & `windows-cuda-dryrun` now apply `pr33386` matching `windows-cpu`, `release-windows.yml:112,281`, and `macos-ci.yml:173,584` (`actionlint` exit `0`). Note: `validate-windows-cuda-cache.yml:150,340` still omit `pr33386` (manual validator, untouched). Unverified `cuda_12.8.0_windows_network.exe` download remains open. |
| `macos-ci.yml` (`macos-native`, `macos-parity-compare`) | macOS `arm64` (`macos-15`) & `x86_64` (`macos-15-intel`) | **CPU** / **Metal** (experimental) | Native dylibs + `47/47` exports + C99 + POSIX + loader/sampling/paged_kv/expert_cache + Rust + Qwen2.5-0.5B CPU parity vs Linux + tarball relocation; Metal plugin compiled and probed (`NOT_TESTED_NO_METAL_DEVICE` if no Metal device) | **Physical CPU + Cross-OS parity**; **Compilation only** (Metal unless runner exposes GPU) | `pr33386` applied on `x86_64` only (correct). |
| `publish-pypi.yml` | Linux x86_64 (`manylinux_2_28`) | **CPU** (`zwaan-inference`) + **CUDA 12.8** (`zwaan-inference-cuda`) | Dual disjoint wheel build, canonical `libggml-base.so.1` SHA-256 parity check, `twine --strict`, dual-package install + zero-overlap + uninstall CPU fallback, OIDC Trusted Publishing (`attestations: true`) | **CPU runtime + CUDA compile-only** (no physical GPU on hosted runner) | Lacks `actions/attest-build-provenance` for GitHub-side non-PyPI artifacts & SBOM attachments (owner-gated). Unverified `sh.rustup.rs` curl-pipe-sh inside container. |
| `release-windows.yml` | Windows x86_64 | **CPU** + **CUDA 12.8** | Builds CPU & CUDA portable ZIPs + `.sha256` + `BUILD_PROVENANCE.json` + reused Rust bin manifest verification, uploads to GitHub Release | **CPU test + CUDA compile-only** | Missing `actions/attest-build-provenance`, SBOM attachment, and Authenticode signing. Unverified `cuda_12.8.0_windows_network.exe` download. |
| `release-macos.yml` | macOS `arm64` & `x86_64` | **CPU** + **Metal** (experimental) | Builds CPU & Metal portable `.tar.gz` + `.sha256` + `BUILD_PROVENANCE.json`, verifies `47/47` exports & POSIX test, uploads to GitHub Release | **CPU test + Metal compile-only** | Explicitly disclaims Apple Developer signing/notarization. Missing `actions/attest-build-provenance` & SBOM attachment. |
| `pr-policy.yml`, `triage.yml`, `release-drafter.yml`, `compatibility-discovery.yml`, `hardware-manual.yml`, `cuda-substrate-cache.yml`, `cuda-sharded-build.yml`, `validate-*.yml` | Linux / Windows | Governance / Cache / Manual | PR policy (`workflow_run`, default-branch checkout only), weekly read-only discovery, cache warming/validation, opt-in `.cu` shard planner (`#49`) | **Governance / Infrastructure** | Added `cuda-sharded-build.yml` (`workflow_dispatch`, `contents: read`, SHA-pinned, zero `id-token`/cache-save). Removed unused `inputs.runner_label` from `hardware-manual.yml`. Three Z5.2/`#48` `validate-*.yml` workflows remain manual `workflow_dispatch`. |

---

## 2. Local Linux Distribution Validation Results

### 2.1 Strict C99 ABI Header Compile & Check

- Command: `cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o /tmp/test_zwaan_c99_abi && /tmp/test_zwaan_c99_abi`
- Result: **`PASS: zwaan C99 static ABI check ok` (exit `0`)**
- Note: `verifier` (#11) additionally confirmed `cc -std=c99 -Wall -Wextra -Werror -pedantic -fsyntax-only -x c include/zwaan_engine.h` passes (`47/47` symbols, `ZWAAN_ENGINE_ABI_VERSION 1u`); `-pedantic` flags POSIX `dlsym` `void*`-to-fn-ptr casts inside `tests/cpp/test_zwaan_c99_abi.c`.

### 2.2 Clean Source Distribution (`sdist`) & `MANIFEST.in` Verification

- Command: `python3 -m build --no-isolation --sdist --outdir /tmp/zwaan-z10f-dist .`
- Result: **`PASS`** (`zwaan_inference-0.1.0b5.tar.gz`)
- Included provenance/license files verified via `tar -tzf`:
  - `LICENSES/Apache-2.0.txt`, `LICENSES/MIT.txt` (newly added for upstream `reuse lint`)
  - `.reuse/LICENSES/Apache-2.0.txt`, `.reuse/LICENSES/MIT.txt`
  - `NOTICE`, `REUSE.toml`, `LICENSE`, `THIRD_PARTY_LICENSES.txt`, `SECURITY.md`, `deny.toml`
  - `engine/patches/ggml-cpu-q40-repack-pr33386.patch`
- Legacy/oracle exclusions verified: **0 matches** for `argus_cache`, `integrations/`, `argus_engine`, `argus_abi_compat`, `llama_ref`, `test_native_libargus`.

### 2.3 Linux Native CPU Wheel Build & ELF Security Audit

- Inputs (fresh offline Rust release build + existing isolated native/GGML libs):
  - Rust release binaries: `cargo build --offline --manifest-path rust/Cargo.toml --target-dir /tmp/zwaan-z10f-cargo --release --bins` (`1m 16s`, exit `0`; `zwaan` 6,231.5 KiB stripped, `zwaand` 8,024.5 KiB stripped).
  - Native engine libs: `scratch/z10b-builds/integrated/cmake/out` (`47` `zwaan_*` symbols, `RUNPATH [$ORIGIN]`, zero `libllama`/`libgomp`/`argus`/`cuda`).
  - GGML CPU substrate: `scratch/z66-results/build-ggml-pr33386/bin` (`libggml.so.1`, `libggml-base.so.1`, 14 `libggml-cpu-*.so` ISA variants, `RUNPATH [$ORIGIN]`, zero `libllama`/`libgomp`/`cuda`).
- **`manylinux_2_28_x86_64` gate check:** **Correctly rejected** (`RuntimeError: GLIBC symbols ['GLIBC_2.33', 'GLIBC_2.34', 'GLIBC_2.38'] in libzwaan_native_core.so.1 exceed manylinux cap GLIBC_2.28`), confirming PyPI-portable wheels must build in CI's pinned `manylinux_2_28_x86_64` container.
- **`linux_x86_64` native CPU wheel build:** **`PASS`** — `zwaan_inference-0.1.0b5-py3-none-linux_x86_64.whl` (**`14.26 MiB`**, well under `95 MiB` cap; `libs=19`, `bins=2`).
- **Forbidden NVIDIA library guard test:** **`PASS`** — `_audit_elf` rejected `libcudart.so.12`, `libcublas.so.12`, `libnvidia-ml.so.1`, `libnvrtc.so.12`, `libcudnn.so.9`, and `libcuda.so.1`.
- **Tooling gaps locally:** `patchelf`, `auditwheel`, and `twine` are not installed in the sandbox (`RUNPATH [$ORIGIN]` was already baked at CMake build time and verified with `readelf -d`; `twine check --strict` and `auditwheel show` run in GitHub CI).

### 2.4 Fresh Venv Lifecycle Test (Install → Smoke → Reinstall/Upgrade → Uninstall)

| Step | Command / Assertion | Result |
|---|---|---|
| Clean install | `pip install --no-deps --no-index zwaan_inference-0.1.0b5-py3-none-linux_x86_64.whl` | **`PASS`** |
| Zero runtime deps | `[r for r in md.requires("zwaan-inference") if "extra ==" not in r] == []` | **`PASS`** |
| CLI entry points | `zwaan --version` → `zwaan 0.1.0-beta.5`; `zwaand --version` → `zwaand 0.1.0-beta.5` | **`PASS`** |
| `NativeEngine` smoke | `implementation_name='zwaan_native'`, `backend_name='cpu'`, `capability_flags=316`, `devices=[('11th Gen Intel(R) Core(TM) i5-11300H @ 3.10GHz', 'cpu')]` | **`PASS`** |
| Zero `libllama` / `libgomp` in `/proc/self/maps` | Neither substring present after loading `NativeEngine` | **`PASS`** |
| Zero banned Python imports | `torch`, `numpy`, `httpx`, `fastapi`, `uvicorn`, `pydantic`, `argus_cache` absent | **`PASS`** |
| Upgrade from prior `0.1.0b5` | Tested locally via `pip install --no-deps --no-index --force-reinstall` | **`PASS` (local)** / **`NOT_TESTED` (remote PyPI `0.1.0b5` unavailable offline, no cached prior wheel on disk)** |
| Clean uninstall | `pip uninstall -y zwaan-inference`; `importlib.util.find_spec("zwaan") is None`; `venv/bin/{zwaan,zwaand}` absent | **`PASS`** |

### 2.5 Test Suites & Provenance Tooling

| Suite | Result | Notes |
|---|---|---|
| `NO_PROXY=127.0.0.1,localhost python3 -m pytest -q tests/test_import_hygiene.py tests/test_python_client.py tests/test_ci_workflows.py tests/test_pr_policy.py` | **`85 passed in 6.44s`** | Includes 2 new regression tests (`os` import in `zwaan/native.py`, workflow `image:` digest pinning). |
| `python3 -m pytest -q tests/test_cuda_substrate_cache.py tests/test_rust_bin_artifact.py tests/test_macos_packaging.py tests/test_gpu_impact.py tests/test_triage.py tests/test_fetch_pinned_model.py` | **`80 passed, 1 skipped in 6.38s`** | All packaging/cache/triage checks green. |
| `python3 tools/packaging/verify_provenance.py` + `--self-test` | **`PASS`** (`files_checked=1000`, `errors=0`, `negative_cases=6`) | Checks `LICENSES/` + `.reuse/LICENSES/`. |
| `python3 tools/packaging/generate_sbom.py --self-test` | **`PASS`** (`rust_pkgs=149`, `py_runtime_deps=0`, `cdx_sha256=ddd58a2b6c7c`, `spdx_sha256=e1575854f56b`) | Includes `SOURCE_DATE_EPOCH` determinism + variation check. |
| `bash -n scripts/*.sh` | **`PASS`** (7/7 scripts) | Matches hardened `ci.yml:141`. |
| `python3 scripts/compare_kv_tiers.py --self-test` + `pytest -q tests/test_eval_kat_paired_risk.py` | **`PASS`** (`3 passed, 4 subtests passed`) | Existing evidence helpers intact. |

### 2.6 Step 3 Final Integrated Gate (`17ff7fc`, Fresh CPU-Only `-j 2` Builds)

| Check | Exact Output / Artifact | Result |
|---|---|---|
| `verify_provenance.py` + `--self-test` | `7/7 PASS`, `files_checked=1094`, `errors=0`, `negative_cases=6` | **`PASS`** |
| `generate_sbom.py --self-test` | `rust_pkgs=149, py_runtime_deps=0, ggml_rev=1579b0254527, pr33386_sha256=9b1f8482839d, cdx_sha256=144d6c093436, spdx_sha256=69c4db35493a` | **`PASS`** |
| Strict C99 ABI compile | `cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl` | **`PASS`** |
| `pytest -q` (5 files, loopback `NO_PROXY`) | `test_import_hygiene`, `test_python_client`, `test_ci_workflows`, `test_pr_policy`, `test_compatibility_registry` → **`91 passed in 3.18s`** | **`PASS`** |
| Fresh integrated C++ native build (`-j 2`) | `libzwaan_native_{core,runtime,engine}.so` (`1m 31s`, GCC 16.2.1, reusing `z66-results/build-ggml-pr33386/bin`): **`47/47`** `zwaan_*` symbols, `RUNPATH [$ORIGIN]`, zero `libllama`/`libgomp`/`argus`/`cuda` | **`PASS`** |
| Fresh integrated Rust release build (`--offline -j 2`) | `zwaan` (`6,231.7 KiB` stripped), `zwaand` (`8,025.5 KiB` stripped) (`2m 24s`) | **`PASS`** |
| Clean `sdist` (`MANIFEST.in`) | `zwaan_inference-0.1.0b5.tar.gz` (**`745K`**, `sha256: eb398ec8ccee53a5ad1953feb6c764d09b23a1455e317a1f8c4d72090a5f6218`); includes `zwaan_arch_catalog_{dense,moe}.cpp`, `zwaan_ssm_ops.{h,cpp}`, `zwaan_rwkv_ops.cpp`, `zwaan_encoder_ops.cpp`, `LICENSES/*`; zero legacy/reference files | **`PASS`** |
| Clean `linux_x86_64` wheel | `zwaan_inference-0.1.0b5-py3-none-linux_x86_64.whl` (**`14.37 MiB`**, `libs=19`, `bins=2`, `sha256: 6224c61c866121975e89be83a929b078b37747a4f2665711adc01ff7467b11bc`) | **`PASS`** |
| Fresh venv install → smoke → uninstall | `runtime_reqs == []`, `zwaan 0.1.0-beta.5` / `zwaand 0.1.0-beta.5`, `from zwaan import PagedKvParams`, `NativeEngine` (`zwaan_native`, `cpu`, `capability_flags=316`, zero `libllama`/`libgomp` in `/proc/self/maps`), clean uninstall (`zwaan` unimportable, entry points removed) | **`PASS`** |

### 2.7 Z10-Final Remaining Closure (`#100`, `c6f5e8c`)

| Check | Exact Output / Result | Status |
|---|---|---|
| Fresh `c6f5e8c` C++ (`-j 2`) + Rust (`--offline -j 2`) + `sdist` + wheel | `libzwaan_native_{core,runtime,engine}.so` (`1m 35s`, **`47/47`** `zwaan_*` exports, zero `libllama`/`libgomp`/`argus`/`cuda`); Rust (`2m 31s`); `sdist` **`745K`** (`sha256: a0e30a8571efa2066cd33b8dcb03a9d7d214b647fe0db06c05f76f31cdcaf6ca`); `linux_x86_64` wheel **`14.37 MiB`** (`libs=19`, `bins=2`, `sha256: 6224c61c866121975e89be83a929b078b37747a4f2665711adc01ff7467b11bc`) | **`PASS`** |
| Test-hook isolation (`#7b`) | `nm -D --defined-only` & `nm -C --defined-only` filtering `for_test\|corrupt_seq_byte_for_test\|ZWAAN_ENABLE_TEST_HOOKS` → **`NONE`** on all 3 release `.so`s | **`PASS`** |
| `uvx twine check --strict` | `zwaan_inference-0.1.0b5-py3-none-linux_x86_64.whl: PASSED`, `zwaan_inference-0.1.0b5.tar.gz: PASSED` (`TWINE_EXIT=0`) | **`PASS`** |
| `uvx auditwheel show` | Consistent with `"linux_x86_64"` (external `libc.so.6` up to `GLIBC_2.39`, `libm.so.6` up to `GLIBC_2.43`, `libstdc++.so.6` up to `GLIBCXX_3.4.30`; confirms `manylinux_2_28` build requires CI manylinux image, `AUDITWHEEL_EXIT=0`) | **`PASS`** |
| `uvx reuse --root <wt> lint` | **`1091 / 1091`** files REUSE 3.3 compliant (`Apache-2.0, MIT`, `0` errors) | **`PASS`** |
| `cargo-audit 0.22.1` | `Loaded 1691 security advisories`, `Scanning rust/Cargo.lock (149 crate dependencies)` → **`AUDIT_EXIT=0`** | **`PASS`** |
| `cargo-deny 0.19.0` | `advisories ok, licenses ok, sources ok, bans FAILED` (`bug[unresolved-workspace-dependency]` false-positive on path-only `zwaan-core.workspace = true` in `zwaan-cli`/`zwaand`, `wildcards="deny"` preserved!) | **`PARTIAL` (tool bug)** |
| `rhysd/actionlint` | Prior full-dir scan: exit `1` solely on `info`-level shellcheck hints (`SC2016`, `SC2086`, `SC2012`, `SC2035`), `0` YAML/pinning errors. Edited `windows-ci.yml` + new `cuda-sharded-build.yml`: **`ACTIONLINT_EXIT=0`** | **`PASS`** |
| `docker/Dockerfile.cpu` real build & smoke (`#7c`) | Built (`--cpuset-cpus="0,1"`, `7m 48s`, `Size=171689589`, `User=zwaan`, `uid=999(zwaan)`), `zwaan 0.1.0-beta.5` / `zwaand 0.1.0-beta.5`, `/opt/zwaan/lib` → **`ZERO_FORBIDDEN_LIBS`**, `ldd` clean, default `ENTRYPOINT` loopback `127.0.0.1:8090/health` → `{"busy":false,"engine_mode":"inprocess","service":"zwaand","status":"ok","upstream":"inprocess://libzwaan_native_engine","version":"0.1.0-beta.5"}`; temp image deleted | **`PASS`** |
| `generate_pep503_index.py` + `GGML_CPU_ALL_VARIANTS=ON` SSE4.2 audit (`#41`) | `--self-test` + live wheel/sdist generation & `--check` PASS (`pypi:repository-version 1.1`, `#sha256=`). `libggml-cpu-sse42.so`: `233` SSE4.2 ops (`pmulld`/`pcmp`/`crc32`/`roundps`/`ptest`), **`0`** AVX/FMA/YMM/ZMM ops, `RUNPATH [$ORIGIN]`; `libggml-cpu-x64.so`: **`0`** AVX/FMA/YMM/ZMM ops | **`PASS`** |
| Verification suite (`#100`) | `verify_provenance.py` (`1095/1095`, `errors=0`, `negative_cases=6`), `generate_sbom.py --self-test` (`cdx_sha256=f2c3d78fe397`, `spdx_sha256=dd05af5c3cfd`), `compatibility_discovery.py --self-test`, `bash -n scripts/*.sh`, `pytest` (5 files + `ZWAAN_VERIFY_LIB_DIR`) → **`95 passed in 3.94s`** | **`PASS`** |

### 2.8 Nightly ASan/UBSan Fix, `EC_PROD_SRCS` Sync & `#50` Draft (`#124`, `5031112`)

| Check | Exact Output / Result | Status |
|---|---|---|
| `/tmp/test_native_loader_asan` (`nightly.yml:58-66`, exact flags, `ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`) | `ALL test_zwaan_native_loader PASSED` (`fds=6`, exit `0`, zero ASan/LSan/UBSan findings) | **`PASS`** |
| `/tmp/test_paged_kv_asan` (`nightly.yml:67-88`, `-Iengine/src` + verified transitive closure of `is_native_supported_arch`) | `test_zwaan_paged_kv: 302 passed, 0 failed` (`[SKIP] test_heterogeneous_migration_and_eviction (no GPU device)`, exit `0`, zero ASan/LSan/UBSan findings) | **`PASS`** |
| `/tmp/test_zwaan_expert_cache_asan` (`ci.yml:301-307`, synced `EC_PROD_SRCS` + `18` missing Z10-Final `.cpp` files) | `[ec-runtime-lfu] enq=289 done=289 evict=289 busy=109 null_sync=87 fail=0`, `[cpu-split-runtime] parity=0.00e+00`, `[z10b-05b-d11-boundary] actions=6/6 events=8/8 max_eval_ns=1820`, `ALL Z6.2 EXPERT CACHE UNIT & RUNTIME CONCURRENCY TESTS PASSED` (exit `0`, zero ASan/LSan/UBSan findings) | **`PASS`** |
| `docker/Dockerfile.manylinux-cuda128` (`#50` draft) | Drafted with pinned `MANYLINUX_IMAGE` base digest (`@sha256:70ef1f19...`) and CUDA `12.8` devel RPMs matching `publish-pypi.yml`; clearly marked owner-gated for GHCR publish & `@sha256` pin (`publish-pypi.yml` untouched) | **`DRAFT`** |

### 2.9 Step 3D Final Security, REUSE, SBOM & Distribution Pass (`#181`, `c27d79f05e189d0280474596e668dbfec0088d7e`)

| Check | Exact Output / Result | Status |
|---|---|---|
| `uvx reuse --root <wt> lint` | **`1129 / 1129`** files compliant with REUSE 3.3 (`Apache-2.0, MIT`, `0` bad/obsolete/missing/unused/errors) | **`PASS`** |
| `verify_provenance.py` + `--self-test` | `7/7 PASS`, `files_checked=1136`, `errors=0`, `negative_cases=6` | **`PASS`** |
| `generate_sbom.py --self-test` | `rust_pkgs=149, py_runtime_deps=0, ggml_rev=1579b0254527, pr33386_sha256=9b1f8482839d, cdx_sha256=200069a59f05, spdx_sha256=5513ded25297` | **`PASS`** |
| `generate_pep503_index.py --self-test` / `compatibility_discovery.py --self-test` / `bash -n scripts/*.sh` | All **`PASS`** | **`PASS`** |
| Full `pytest -q` (`NO_PROXY=127.0.0.1,localhost`) | **`262 passed, 24 skipped, 4 subtests passed in 15.85s`** | **`PASS`** |
| `cargo-audit` / `cargo-deny` | Binaries absent from `PATH` (`~/.cargo/bin` missing; `/tmp/z10f-sec-tools` cleaned earlier). `git diff c6f5e8c..c27d79f` confirmed **0 diff** in `rust/Cargo.{toml,lock}`, `deny.toml`, `rust/deny.toml`, `pyproject.toml`, `CHANGELOG.md`, `include/zwaan_engine.h`, so `c6f5e8c` results stand (`cargo-audit 0.22.1`: `EXIT=0`, `149` crates / `1691` advisories; `cargo-deny 0.19.0`: `advisories ok, licenses ok, sources ok, bans FAILED` solely from `bug[unresolved-workspace-dependency]` on `zwaan-core.workspace = true`). | **`CARRIED` (`0` lockfile diff)** |
| Fresh `c27d79f` C++ (`-j 2`, `1m 27s`) + Rust (`--offline -j 2`, `2m 14s`) | **`47`** `T zwaan_` exports, `nm -D/-C` test-hook scan `NONE_D`/`NONE_C`, `ZERO_FORBIDDEN_NEEDED`; `zwaan` (`6236.4 KiB` stripped), `zwaand` (`8022.6 KiB` stripped) | **`PASS`** |
| Fresh `sdist` (`MANIFEST.in`) | `zwaan_inference-0.1.0b5.tar.gz` (**`774K`**, `sha256: abb0a10048efa478f7560f2618781a6659989d707f441fcb217827e7ba7b7266`) | **`PASS`** |
| Fresh `linux_x86_64` wheel | `zwaan_inference-0.1.0b5-py3-none-linux_x86_64.whl` (**`14.43 MiB`**, `libs=19`, `bins=2`, `sha256: 8b89e5f6cdf86a9c6b747f445ded08babdb30e82681693eb9fa9d2ef18ec6c4a`) | **`PASS`** |
| `uvx twine check --strict` + `uvx auditwheel show` | `twine`: `PASSED` on both (`TWINE_EXIT=0`); `auditwheel show`: `"linux_x86_64"` (`GLIBC_2.39`/`2.43`/`GLIBCXX_3.4.30` host constraint, `AUDITWHEEL_EXIT=0`) | **`PASS`** |
| Clean `/tmp` venv install → smoke → uninstall | `zwaan 0.1.0-beta.5` / `zwaand 0.1.0-beta.5`, `SMOKE: zwaan_native cpu 316 [('11th Gen Intel(R) Core(TM) i5-11300H @ 3.10GHz', 'cpu')]`, `RUNTIME_REQS: [] BANNED_IMPORTS: 0`, zero `libllama`/`libgomp` in `/proc/self/maps`, `UNINSTALL_OK`; temp venv & `/tmp/z10f-3d-*` removed | **`PASS`** |

### 2.10 Wave A3 Clean Unmodified GGML `1579b02` ASan/LSan/UBSan & Leak Fix (`#190`, `fe29703`)

All three sanitizer binaries built with `-std=c++17 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer` and executed with `ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` against **unmodified** `scratch/z66-results/backend-base` (`libggml-cpu-icelake.so`, zero `pr33386` patch). Temp binaries removed after execution.

| Check | Verbatim Output | Status |
|---|---|---|
| `/tmp/z10f_native_loader_asan` (`nightly.yml:58-66` flags) | `PASS [valid_2shard_and_inspect_vs_mmap_parity]`, `PASS [zero_fd_leak_after_partial_init_and_unmap] fds=6`, `ALL test_zwaan_native_loader PASSED` (exit `0`, zero findings) | **`PASS`** |
| `/tmp/z10f_paged_kv_asan` (`nightly.yml:67-88` flags) | `load_backend: loaded CPU backend from .../scratch/z66-results/backend-base/libggml-cpu-icelake.so`, `[SKIP] test_heterogeneous_migration_and_eviction (no GPU device)`, `test_zwaan_paged_kv: 302 passed, 0 failed` (exit `0`, zero findings) | **`PASS`** |
| `/tmp/z10f_expert_cache_asan` (`ci.yml:301-307` exact `EC_PROD_SRCS`) | `load_backend: loaded CPU backend from .../scratch/z66-results/backend-base/libggml-cpu-icelake.so`, `[ec-runtime-lfu] enq=267 done=267 evict=267 busy=120 null_sync=100 fail=0`, `[cpu-split-runtime] parity=0.00e+00 rebuild_fail/release/regrowth/midstep/owner OK`, `[SKIP] real ARGETRC v1 traces (set ZWAAN_TRACE_DIR)`, `[z10b-01b/32] meta_controller clamps/overrides/dwell/fallback + shadow_scratch OK`, `[z10b-05b-d11-boundary] actions=6/6 events=8/8 uma/cg0/frag/timeout/audit=OK max_eval_ns=999`, `ALL Z6.2 EXPERT CACHE UNIT & RUNTIME CONCURRENCY TESTS PASSED` (exit `0`, zero findings) | **`PASS`** |
| `pytest` 3-file leak fix (`tests/test_validation_runner.py`) | Guarded fake `colab` mocks in `test_colab_resume_and_checksum_mismatch` and `test_colab_heartbeat_stall_aborts_with_infrastructure_error` to only write `lpath` on `download` + added `cwd=tmp_path`. Full `NO_PROXY=127.0.0.1,localhost python3 -m pytest -q`: **`262 passed, 24 skipped, 4 subtests passed in 17.49s`**, `0` leaked `s1`/`sessions`/`usage` files in `git status -s`. | **`PASS`** |
| `docs/plans/z10f-pr33386-removal-plan.md` | Complete file-by-file removal inventory (patch, 6 workflows / 11 apply lines, `build_backend.sh`, `generate_sbom.py`, `verify_provenance.py`, `colab_z10f_real_models.py`, `test_ci_workflows.py`, internal headers, `MANIFEST.in`/`NOTICE`/`REUSE.toml`/`THIRD_PARTY_LICENSES.txt`/`AGENTS.md`, living vs historical docs, cache/SBOM/rollback plan). `pr33386` **not** deleted yet (awaiting Wave B + owner approval). | **`DRAFT`** |

### 2.11 Wave C4 Final REUSE, Provenance, SBOM & `pytest` Pass (`#232`, `0353a0b`)

| Check | Exact Output / Result | Status |
|---|---|---|
| `uvx reuse --root <wt> lint` | **`1149 / 1149`** files compliant with REUSE 3.3 (`Apache-2.0, MIT`, `0` bad/obsolete/missing/unused/errors) | **`PASS`** |
| `verify_provenance.py` + `--self-test` | `7/7 PASS`, `ok=True`, `files_checked=1156`, `errors=0`, `negative_cases=6` | **`PASS`** |
| `generate_sbom.py --self-test` | `rust_pkgs=149, py_runtime_deps=0, ggml_rev=1579b0254527, pr33386_sha256=9b1f8482839d, cdx_sha256=d92daab6d94a, spdx_sha256=54d8ba9494d2` | **`PASS`** |
| Full `pytest -q` (`NO_PROXY=127.0.0.1,localhost`) | **`263 passed, 24 skipped, 4 subtests passed in 15.62s`**; `git status -s` completely empty (`0` leaked files) | **`PASS`** |
| `docs/plans/z10f-pr33386-removal-plan.md` | Updated with Wave B (`07936c7`) dense `Q4_0` + unmodified GGML `1579b02` MoE results — **all technical preconditions MET; ready for single owner approval** (`pr33386` untouched). | **`READY`** |

---

## 3. Remaining Distribution Blockers / Owner-Gated Pre-Release Actions

1. **TestPyPI / Live `0.1.0b5` → `0.1.0` upgrade test:** Execute on networked runner / maintainer machine before publishing `v0.1.0` (`twine check --strict` now verified locally).
2. **Real-world `manylinux_2_28_x86_64` wheel & dual-package CUDA `12.8` check:** Confirm `publish-pypi.yml` dry-run / RC artifacts pass `auditwheel`, `twine --strict`, `ldd`/`nm` dynamic `cudart` audit (`IP-03`), and `zwaan-inference-cuda` uninstall fallback.
3. **Align `validate-windows-cuda-cache.yml:150,340` (`pr33386`):** `windows-ci.yml` (`windows-cpu`, `linux-cpu-golden`, `windows-cuda-dryrun`) is now aligned with `release-windows.yml` and `macos-ci.yml` (`x86_64`). Decide post-C3 whether `pr33386` stays `INTERIM_RETAINED` or is removed repo-wide.
4. **GitHub Artifact Attestations + SBOM release attachments:** Pin verified `actions/attest-build-provenance` 40-char SHA and attach `sbom.cdx.json` / `sbom.spdx.json` in `release-windows.yml`, `release-macos.yml`, and `publish-pypi.yml`.
5. **Physical GPU runtime verification:** CUDA (Colab SM75 / RTX 3050 Ti SM86), Metal, ROCm, and Vulkan remain **`NOT_TESTED` / compile-only** on hosted CI runners; do not claim physical GA support for unverified backends.
6. **Release signing & tag protection:** GPG/SSH sign `v0.1.0` tag (`git tag -s`) and apply split tag rulesets in `tools/github/config/rulesets.json`.
7. **Live `cargo-deny 0.19.0` `bans` bug:** Track upstream `bug[unresolved-workspace-dependency]` on local path-only `zwaan-core.workspace = true` without weakening `wildcards = "deny"`.

---

### 2.12 Wave 4C Final CPU-Only Verification (`0f5fc9d81063004ca28bd060529245e03fd58dbb`)

Fresh CPU-only builds (`CUDA_VISIBLE_DEVICES=""`, `-j 2`, unmodified GGML `scratch/z66-results/backend-base` `1579b02`, zero `pr33386`). All `/tmp/z10f-4c-*` temp directories cleaned afterwards.

| Check | Exact Output / Artifact | Status |
| --- | --- | --- |
| `verify_provenance.py --self-test` | `PASS: verify_provenance.py self-test (live files_checked=1355, negative_cases=7)` | **`PASS`** |
| `generate_sbom.py --self-test` | `rust_pkgs=149, py_runtime_deps=0, ggml_rev=1579b0254527, ggml_patches=0, cdx_sha256=aa1e63bd1e90, spdx_sha256=663e8bae139b` | **`PASS`** |
| `generate_pep503_index.py --self-test` | `generate_pep503_index self-test PASS` | **`PASS`** |
| `uvx reuse --root . lint` | **`1346 / 1346`** compliant with REUSE 3.3 (`Apache-2.0, MIT`, `0` errors) | **`PASS`** |
| Full CPU-only `pytest -q` (`NO_PROXY=127.0.0.1,localhost`) | **`265 passed, 25 skipped, 4 subtests passed in 18.81s`** (`0` leaked files) | **`PASS`** |
| Native C++ build (`task-978`, `2m 13s`) + Rust (`task-979`, `--offline -j 2`, `2m 31s`) | `libzwaan_native_engine.so`: **`47`** `T zwaan_`; `libzwaan_native_ext.so`: **`57`** `T zwaan_` (`+6` additive: `zwaan_spec_probe_capabilities`, `zwaan_spec_session_{default_params,create,free,generate,get_stats}`); `DT_NEEDED`: **`ZERO_FORBIDDEN_DEPS`** (`libllama`/`libmtmd`/`libgomp`/`libpython`/`liburing`/`argus`/`cuda`); test hooks: **`NONE`** | **`PASS`** |
| Strict C99 ABI tests | `test_zwaan_c99_abi.c` (`-Wall -Wextra -Werror`) **`PASS`** (`impl=zwaan_native backend=cpu devices=0`); `test_zwaan_ext_c99_abi.c` (`-Wall -Wextra -Werror -pedantic`) **`PASS`** (`57/57 symbols, 5/5+ngram ABI_MISMATCH, zero forbidden deps`) | **`PASS`** |
| `nightly.yml` symbol closure (`nm` BFS) | `NIGHTLY_PAGED_KV_MISSING=0`, `NIGHTLY_LOADER_MISSING=0` | **`PASS`** |
| Clean `sdist` (`MANIFEST.in`) | `zwaan_inference-0.1.0b5.tar.gz` (`1024147` B, `sha256:3cd2219c53efc32ab6dadfae070f78701689f7349917e2281c5d75dffd96775b`); includes all 6 `include/zwaan_*.h` + `zwaan/_ext_ffi.py`, zero `scratch/` | **`PASS`** |
| Clean `linux_x86_64` wheel | `zwaan_inference-0.1.0b5-py3-none-linux_x86_64.whl` (**`15.00 MiB`**, `15728751` B, `libs=20, bins=2`, `sha256:a81ed4eaccb118b516a7607ff8b46c67d5e8b84bed30f7bb2c79952d61d5fe28`); contains `_lib/libzwaan_native_ext.so.1` (`704960` B / `688.4 KiB`) + 5 `_include/zwaan_*.h` + `_ext_ffi.py` (`1980-01-01 00:00:00`) | **`PASS`** |
| `uvx twine check --strict` + `uvx auditwheel show` | `twine`: `PASSED` on both wheel & sdist; `auditwheel show`: `"linux_x86_64"` (`GLIBC_2.39`/`2.43`/`GLIBCXX_3.4.30` host constraint; `manylinux_2_28` builds in CI) | **`PASS`** |
| Clean `/tmp` venv lifecycle | `zwaan 0.1.0-beta.5` / `zwaand 0.1.0-beta.5`, `RUNTIME_REQS=[]` (`EXTRAS=3`), `EXT_LIB=libzwaan_native_ext.so.1`, `EXT_HDRS=5`, `NativeEngine().capabilities()` (`implementation_name='zwaan_native', backend_name='cpu', capability_flags=316`), `ctypes.CDLL` ext load OK, `PROC_MAPS=CLEAN`, `PYTHON_IMPORTS=CLEAN`, `UNINSTALL_IMPORT=GONE`, `UNINSTALL_BINS=GONE` | **`PASS`** |

**P0 CI-blocking drift found (NOT edited — outside Wave 4C `OWNS ONLY` list, escalated to coordinator):**
- `.github/workflows/ci.yml:274` (`test "$EXT_SYM_COUNT" -eq 51` -> `57`)
- `.github/workflows/macos-ci.yml:257` (`test "$EXT_SYM_COUNT" -eq 51` -> `57`)
- `.github/workflows/release-macos.yml:213` (`test "$EXT_SYM_COUNT" -eq 51` -> `57`)
- `.github/workflows/windows-ci.yml:132` (`assert len(syms)==51` -> `57`)
- `.github/workflows/release-windows.yml:133` (`assert len(syms)==51` -> `57`)

*(Note: `cargo-audit`/`cargo-deny` absent from `PATH`/`~/.cargo/bin`; `0` lockfile diff since `c6f5e8c`. Prior item §3.3 on `pr33386` is resolved — `pr33386` removed.)*
