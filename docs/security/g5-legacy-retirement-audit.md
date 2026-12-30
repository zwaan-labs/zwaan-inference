# Z10-B.5 G5 Legacy Retirement Readiness Audit (`Z10B-38`, `#43`)

- **Snapshot:** `origin/main` @ `b9894d9c72d5bb536492a3b91015d87205f4bf1c`
- **Policy Reference:** [`docs/architecture/zwaan-legacy-retirement-policy.md`](../architecture/zwaan-legacy-retirement-policy.md)
- **Overall G5 Readiness Verdict:** **`BLOCKED / NOT_READY_FOR_DELETION`** (zero legacy files deleted or renamed in Z10-B.5; `integrations/llama.cpp/argus.patch` preserved untouched per `AGENTS.md`).

---

## 1. Tracked Legacy & Transition Surfaces Inventory

| Category | Exact Paths | Count | Build / Distribution Exposure | Retirement Status |
|---|---|---:|---|---|
| **Legacy CUDA / reference cache** | `argus_cache/csrc/**` | `24` files | Excluded from `MANIFEST.in` (`prune argus_cache`) and native targets (`engine/CMakeLists.txt:69`). Used only by `ZWAAN_BUILD_REFERENCE=ON`, `ci.yml` (`llama-cpp-patch-build`, `vulkan-compile`), and `nightly.yml` (`rocm-compile-only`). | `BLOCKED` (oracle/compile CI) |
| **Reference `llama.cpp` patch** | `integrations/llama.cpp/argus.patch` (SHA-256 `8fbb1280b88efb3a9d1bf24b4f58478459992e6ba00d4d4be891866185a97acf`), `integrations/llama.cpp/README.md` | `2` files | Excluded from `MANIFEST.in` (`prune integrations`), wheels, ZIPs, tarballs, and native Dockerfiles. Applied in conditional CI reference jobs + manual `scripts/build_backend.sh` / `scripts/rocm_headless_bench.sh`. | `BLOCKED` (oracle & `#43`) |
| **Deprecated `argus_*` C ABI shim** | `include/argus_engine.h`, `engine/src/argus_abi_compat.cpp` | `2` files | Excluded from `MANIFEST.in`. Compiled only with `-DZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON` (default `OFF`, `engine/CMakeLists.txt:14`). | `GATED` (check external callers) |
| **Reference `libllama` ABI adapter** | `engine/src/llama_ref_internal.h`, `engine/src/llama_ref_lifecycle.cpp`, `engine/src/llama_ref_exec.cpp` | `3` files | Excluded from `MANIFEST.in`. Compiled only with `-DZWAAN_BUILD_REFERENCE=ON` (default `OFF`, `engine/CMakeLists.txt:13`). | `BLOCKED` (independent oracle) |
| **Legacy/reference tests** | `tests/test_native_libargus.py`, `tests/cpp/test_{argus_*,ggml_decode_attention,ggml_split_attention,llama_kv_tiers}.cpp` | `11` files | `test_native_libargus.py` excluded from `MANIFEST.in`. `test_ggml_decode_attention.cpp` & `test_argus_adaptive_mtp.cpp` run inside `ci.yml` `llama-cpp-patch-build`. | `BLOCKED` (`llama-cpp-patch-build`) |
| **Reference diff/oracle tools** | `tools/diff_diag/argus_{diff_diag,g3_ref_tokenize,g3_ref_trace}.cpp` | `3` files | Dev-only oracle binaries; not shipped in wheels/ZIPs/tarballs. | `BLOCKED` (oracle parity) |
| **`ARGUS_*` env/define/alias hits** | `rust/`, `engine/`, `zwaan/`, `scripts/`, `tools/` | `151` lines at `b9894d9c` | Exact command: `git grep -n 'ARGUS_[A-Z0-9_]*' b9894d9c -- rust/ engine/ zwaan/ scripts/ tools/` (`151` matching lines / `155` token hits; `+4` `ARGUS_PATCH_REL` lines in `generate_sbom.py` at `e61f554f` -> `155`). Broader scopes are larger (`245` incl. `include/`, `478` incl. `argus_cache/`, `603` incl. `argus_cache/ tests/ .github/`, `1,510` whole-repo unfiltered at `b9894d9c`; verifier `#17` also observed `171` in an alternate grep). Mix of (a) intentional compat fallbacks (`ARGUS_API_TOKEN`, `ARGUS_DEVICE_PCI_BUS_ID`, `argus_routing`, `~/.argus_runtime`), (b) active CLI/tuner refs (`ARGUS_VOC_DIR`, `ARGUS_RS_GPU_OPT`), (c) legacy build defines (`ARGUS_{CUDA,HIP,VULKAN,METAL,CORE_DIR}`), and (d) negative guard checks (`test_import_hygiene.py`, `build_native_wheel.py`). | `PARTIAL` (needs deprecation cycle) |
| **Binary trace magic** | `engine/src/zwaan_expert_cache_lfu.cpp:46` (`"ARGETRC\0"`) | `1` token | On-disk calibration trace magic; renaming breaks existing traces without dual-read v2 format. | `KEEP` (compat reader needed) |

*(Note: Interim CPU patch `engine/patches/ggml-cpu-q40-repack-pr33386.patch` is NOT part of G5 ARGUS retirement — it is tracked separately under `D-04` / `Z10B-40` GGML Patch Independence.)*

---

## 2. Removal Gate Checklist Evaluation (`zwaan-legacy-retirement-policy.md`)

| Gate Step | Status | Evidence / Remaining Blocker |
|---|---|---|
| 1. Identify all internal & external dependencies | `PARTIAL` | Internal references mapped above (`151` `ARGUS_*` matches; CI hooks in `ci.yml:59,479-528` and `nightly.yml:93-114`; `MANIFEST.in:13-20`; `.github/labeler.yml:51-53`). External legacy consumer status documented in policy ADR as none known, though formal deprecation notice for `argus_routing` / `ARGUS_*` env vars has not run yet. |
| 2. Confirm removal breaks zero native functionality | `NOT_READY` | `zwaan_native_*` already has zero compile/link dependency on `argus_cache/csrc` or `libllama`. However, `rust/crates/zwaan-core/src/command/mod.rs:543` (`ARGUS_VOC_DIR`) and `zwaan-cli/src/tuner/` (`ARGUS_RS_GPU_OPT`) still reference legacy env vars (`Z10B-38` / Z10-B.1 cleanup). |
| 3. Replace reference-dependent validation with independent oracles | `BLOCKED` | `ci.yml` (`llama-cpp-patch-build`, `vulkan-compile`) and `nightly.yml` (`rocm-compile-only`) still apply `argus.patch` to build `llama-server` and run `test_ggml_decode_attention.cpp` / `test_argus_adaptive_mtp.cpp`. Native parity prerequisites (`#26`, `#27`, `#28`) and independent differential oracles are not yet closed. |
| 4. Run unit, regression, and physical hardware tests | `NOT_STARTED` | Deferred until steps 1–3 clear. |
| 5. Document removal in commit/changelog notes | `NOT_STARTED` | Deferred to dedicated G5 (`#43`) PR after maintainer approval. |

---

## 3. Safe Sequencing Recommendation (When Unblocked)

1. **Phase A (Zero-risk cleanup, Z10-B.1+):** Migrate active `ARGUS_VOC_DIR` / `ARGUS_RS_GPU_OPT` callers and CLI help text to canonical `ZWAAN_*` names (with deprecation warnings during transition). Keep negative guards (`test_import_hygiene.py`, `build_native_wheel.py`, `build_windows_zip.py`, `build_macos_tarball.py`) permanently.
2. **Phase B (Independent CI oracles):** Switch `ci.yml` `vulkan-compile` and `nightly.yml` `rocm-compile-only` to native `engine/cmake/ggml_substrate` builds (zero `argus.patch`) and replace `test_ggml_decode_attention` / `test_argus_adaptive_mtp` oracle jobs once native parity closes `#26`/`#27`/`#28`.
3. **Phase C (Dedicated G5 PR `#43`, maintainer-approved):** Remove `include/argus_engine.h`, `engine/src/argus_abi_compat.cpp`, `engine/src/llama_ref_*`, `argus_cache/csrc/`, `integrations/llama.cpp/argus.patch`, `tests/test_native_libargus.py`, and `ARGUS_*` env/JSON fallbacks; update `MANIFEST.in` and `tools/packaging/verify_provenance.py`. Preserve Git history and all historical `docs/measurements/` unmodified.

---

## 4. Post-R5 Status Addendum (Rust-First Modernization R0–R5)

Status updated following completion of the R0–R5 modernization series (targeting `v0.1.1-alpha.2` RC):

- **Retired in R0–R5:**
  - **R0:** Removed unused autotune, kernel dispatch, and unused multi-GPU topology paths; fixed extension ABI symbol count docs (`57`); decomposed oversized files below the 1,000-line ceiling; inventoried scattered environment variables.
  - **R1–R2:** Unified policy, configuration, host PCG32 sampling, and stop-sequence/UTF-8 stream filtering inside Rust `zwaan-engine-core` staticlib; removed transitional C++ policy/sampling fallbacks.
  - **R3:** Retired 6 obsolete C++ tokenizer/template files; canonical tokenizer and chat template handling live in `zwaan-engine-core`.
  - **R4:** Migrated GGUF v2/v3 parsing, SafeTensors validation, FIPS 180-4 SHA-256, `ARGETRC` v1 trace parsing, and speculative/n-gram/DFlash2 header policy to `zwaan-engine-core`; removed `engine/src/zwaan_gguf_i2s.{h,cpp}` and final `#include "gguf.h"` usage in `engine/src/`; completed `57/57` extension C99 ABI bindings in `zwaan-core::ext_ffi`.
  - **R5a:** Deleted `include/argus_engine.h` and `engine/src/argus_abi_compat.cpp`; replaced `ZWAAN_BUILD_LEGACY_ARGUS_LIBS` target generation in `engine/CMakeLists.txt` with a fail-closed `FATAL_ERROR` guard when set `ON`; removed obsolete `MANIFEST.in` / `verify_provenance.py` entries and added negative existence checks in `tests/test_import_hygiene.py`.
  - **R5b:** Deleted 2 unreferenced Colab validation scripts (`tools/validation/colab_z10f_phase_d_spec_v2.py`, `tools/validation/colab_z10f_wave_b.py`); removed `ARGUS_LIVE_MODEL` / `ARGUS_G3_NATIVE_MODEL` test env fallbacks in `rust/crates/zwaan-core/tests/native_engine_live.rs` and `rust/crates/zwaand/tests/inprocess_integration.rs`.
- **Still Oracle-Gated / Deprecation-Gated *(prior `v0.1.2-beta.1` label; `v0.1.2` is now the planned first stable release, so remaining items stay oracle/deprecation-gated until post-stable or maintainer scheduling)*:**
  - `argus_cache/csrc/` (24 files), `integrations/llama.cpp/argus.patch`, `engine/src/llama_ref_{internal.h,lifecycle.cpp,exec.cpp}`, and `tests/test_native_libargus.py`.
  - CI reference/oracle jobs: `.github/workflows/ci.yml` (`llama-cpp-patch-build`, `vulkan-compile`) and `.github/workflows/nightly.yml` (`rocm-compile-only`).
  - `zwaand` `--engine subprocess` fallback (`supervisor.rs`, `chat_proxy.rs`, `command/*`, `vram_planner.rs`).
  - 14 `tools/validation/colab_z10*.py` scripts transitively imported by `tests/test_colab_s1_harness.py`.
  - `zwaan/_native_loader.py` discovery consolidation (held untouched pending open PR #131).
  - Public `include/zwaan_engine.h` (`47` exports) and `include/zwaan_{encode,encdec,diffusion,mm,spec}.h` (`57` exports) remain frozen at C99 ABI `v1` (`SOVERSION 1`).
