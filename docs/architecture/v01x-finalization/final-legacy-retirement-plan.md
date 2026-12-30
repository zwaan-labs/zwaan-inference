# Final Legacy Retirement Plan (Part B)

- **Baseline:** `origin/main` @ `bbc7204` (post-R5).
- **Goal:** Complete the retirement of remaining ARGUS-era code, reference adapters, scripts, build flags, compatibility paths, and CI jobs while **preserving independent differential validation** against unmodified upstream `llama.cpp` `1579b02545274244eb159d204218d8dfab37baf0`.
- **Policy reference:** [`../zwaan-legacy-retirement-policy.md`](../zwaan-legacy-retirement-policy.md) and [`../../security/g5-legacy-retirement-audit.md`](../../security/g5-legacy-retirement-audit.md).

---

## 1. Verified Remaining Inventory (`bbc7204`)

| Surface | Exact Paths | Size (Verified) | Active In Native Build? | Retirement Stage |
| --- | --- | --- | --- | :---: |
| **Legacy CUDA/C++ cache** | `argus_cache/csrc/**` | `24` files, `9,157` LOC | No (excluded from `MANIFEST.in` & native CMake) | `L2` |
| **Reference `llama.cpp` patch** | `integrations/llama.cpp/{argus.patch,README.md}` | `2` files, `5,740` LOC | No (CI oracle jobs only) | `L2` |
| **Reference `libllama` ABI adapter** | `engine/src/llama_ref_{internal.h,lifecycle.cpp,exec.cpp}` | `3` files, `1,724` LOC | No (`ZWAAN_BUILD_REFERENCE=OFF`) | `L2` |
| **Legacy Python/C++ tests** | `tests/test_native_libargus.py` (`466L`), `tests/cpp/test_{argus_*,ggml_decode_attention,ggml_split_attention,llama_kv_tiers}.cpp` (`10` files, `2,652L`) | `11` files, `3,118` LOC | No (`ci.yml` `llama-cpp-patch-build` uses 2) | `L2` |
| **Legacy diff-diag tools** | `tools/diff_diag/argus_{diff_diag,g3_ref_tokenize,g3_ref_trace}.cpp` | `3` files, `702` LOC | No (dev-only) | `L2` |
| **Legacy build/bench/install scripts** | `scripts/build_backend.sh`, `rocm_headless_bench.sh`, `p3_local_qwen4_verify.py`, `compare_kv_tiers.py`; legacy aliases in `install_zwaan.sh`, `install_systemd_service.sh`, `uninstall_zwaan.sh` | `7` scripts | No | `L2` / `L4` |
| **Build flags & manifests** | `ZWAAN_BUILD_REFERENCE` (`engine/CMakeLists.txt:13,30,438`); fail-closed retired `ZWAAN_BUILD_LEGACY_ARGUS_LIBS` (`:14-16`, kept while CI/Dockerfiles pass `=OFF`); `MANIFEST.in:24-29`; `verify_provenance.py` exclude list | Config | `=OFF` everywhere | `L2` (remove flag after callers stop passing it) |
| **CI oracle jobs** | `.github/workflows/ci.yml`: `llama-cpp-patch-build`, `vulkan-compile`; `.github/workflows/nightly.yml`: `rocm-compile-only` | `3` CI jobs | CI-only | `L1` |
| **Rust subprocess supervisor** | `rust/crates/zwaand/src/{supervisor.rs,chat_proxy.rs}` (`2` files, `1,479L`), `rust/crates/zwaan-core/src/command/{argv.rs,binary.rs,mod.rs}` (`3` files, `1,845L`), `vram_planner.rs`, CLI `--engine subprocess` flags | `6+` modules | Opt-in `--engine subprocess` only | `L3` |
| **Rust/HTTP legacy aliases** | `~/.argus_runtime` (`config/mod.rs:404`, `lora.rs:233`, `p3_profiles.rs:5`), `ARGUS_*` env vars (`command/mod.rs`, `tuner/mod.rs:231`, `profile.rs:232`), `"argus_routing"` JSON alias (`openai.rs:48`, `openai_validate.rs:38,71,349,437`, `inprocess_http.rs:83`), `DEFAULT_KV_CACHE_TYPE="q4_0"` (`config/mod.rs:56`, `#68`) | Config / API | Cold-path / API compat | `L4` |

### Permanent Keepers (Never Delete)

- **Historical Git tags & releases:** `v0.5.0`–`v2.6.0` (ARGUS era), `v0.1.0-*`, `v0.1.1-alpha.1` (preserved immutable).
- **Historical benchmark evidence:** `docs/measurements/**`, `docs/releases/**`, `docs/security/g5-legacy-retirement-audit.md`, `docs/development/migration-from-argus.md`.
- **Attribution & legal provenance:** `LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.txt`, `REUSE.toml`, `.reuse/LICENSES/**`.
- **On-disk binary trace format:** `"ARGETRC\0"` v1 header magic in `zwaan-engine-core/src/replay_trace.rs` (renaming breaks existing calibration files; keep reader compat).
- **Negative hygiene guards:** `FORBIDDEN_SUBSTRINGS` (`"libargus"`, `"libllama"`) in `tools/packaging/build_*.py`, `cuda_substrate_cache.py`, `tests/test_import_hygiene.py`, `ci.yml` symbol checks, `macos-ci.yml` `otool -L` checks, and `doctor.rs:632`.

*(Already retired in R5 `e0d4775`/`bbc7204`: `include/argus_engine.h`, `engine/src/argus_abi_compat.cpp`, 2 unreferenced Colab scripts, `ARGUS_LIVE_MODEL`/`ARGUS_G3_NATIVE_MODEL` test fallbacks.)*

---

## 2. Four-Stage Retirement Plan (`L1–L4`)

### `L1` — Independent Upstream Oracle & Patch-Free CI (`Target: v0.1.2`)
1. Replace `ci.yml` `vulkan-compile` and `nightly.yml` `rocm-compile-only` builds (which currently apply `integrations/llama.cpp/argus.patch`) with native `engine/cmake/ggml_substrate` builds (`-DGGML_VULKAN=ON` / `-DGGML_HIP=ON`, zero `argus.patch`, zero `libllama`).
2. Stand up a minimal **external oracle harness** that builds **unmodified** upstream `llama.cpp` pinned at `1579b02545274244eb159d204218d8dfab37baf0` (zero patches) for differential token/logit parity (`tools/validation/z8_model_matrix_harness.py` already compares native outputs against unmodified `1579b02`).
3. Retire `ci.yml` `llama-cpp-patch-build` once the two unit tests it runs (`test_ggml_decode_attention.cpp`, `test_argus_adaptive_mtp.cpp`) are either migrated to native equivalents or archived outside active CI.
4. **Rollback:** Revert single workflow PR; native wheels are unaffected.

### `L2` — Delete Inactive ARGUS C++/CUDA/Patch Trees (`Target: v0.1.2` after `L1`)
1. Remove `argus_cache/csrc/**`, `integrations/llama.cpp/argus.patch`, `engine/src/llama_ref_*`, `tests/test_native_libargus.py`, legacy `tests/cpp/test_{argus_*,ggml_decode_attention,ggml_split_attention,llama_kv_tiers}.cpp`, `tools/diff_diag/argus_*.cpp`, and patch-dependent scripts (`build_backend.sh`, `rocm_headless_bench.sh`, `p3_local_qwen4_verify.py`, `compare_kv_tiers.py`).
2. Update `engine/CMakeLists.txt` (`ZWAAN_BUILD_REFERENCE` → fail-closed `FATAL_ERROR` guard matching R5 `ZWAAN_BUILD_LEGACY_ARGUS_LIBS`), `MANIFEST.in`, `tools/packaging/verify_provenance.py`, and CI/Dockerfile invocations in a follow-up cleanup PR.
3. Verify `verify_provenance.py` (`errors=0`), `47 + 57` C99 ABI symbols, `0` leaked symbols, and **Exp 1** (`|Δ| <= 1%` confirming zero hidden runtime dependency).
4. **Rollback:** Clean revert restores files; Git history preserves all deleted code permanently.

### `L3` — Retire `--engine subprocess` (`Target: post-v0.1.2` `v0.1.x`)
1. Prerequisite: wire `zwaand` native in-process endpoints for the 4 features that currently return `use --engine subprocess` (`inprocess_plan.rs:260-269`, `inprocess_embeddings.rs:137`, `api_ops.rs:41`): embeddings (`zwaan_encode.h`), multimodal projector (`zwaan_mm.h`), speculative drafting (`zwaan_spec.h`), and runtime LoRA (or explicitly declare LoRA out of scope for `v0.1.x`). R4d already bound all `57/57` extension symbols in `zwaan-core::ext_ffi`.
2. Emit deprecation warning in `v0.1.2` for `--engine subprocess` and `argus`/`argusd` symlink aliases (`scripts/install_zwaan.sh`).
3. Remove `supervisor.rs`, `chat_proxy.rs`, `command/`, `vram_planner.rs` legacy subprocess path, and `ARGUS_*` env assembly in `command/mod.rs`.
4. **Impact:** Removes ~`3,300+` LOC of Rust subprocess plumbing and eliminates `llama-server` process-management tests (`daemon_integration.rs` migrates to in-process tests).

### `L4` — Config Schema v4 Cutoff (`Target: v0.1.x` minor / breaking config migration `#68`)
1. Retire `DEFAULT_KV_CACHE_TYPE = "q4_0"` in `rust/crates/zwaan-core/src/config/mod.rs:56` → `"f16"` (closes `#68`), with an explicit one-shot migration notice if a user's `config.json` specifies `schema_version <= 3`.
2. Remove `~/.argus_runtime` auto-discovery (`config/mod.rs:404`, `lora.rs:233`, `p3_profiles.rs:5`), `"argus_routing"` JSON alias, `ARGUS_DECODE_PROFILE` / `ARGUS_ADAPTIVE_MTP` / `ARGUS_RS_GPU_OPT` / `ARGUS_VOC_DIR` CLI/env references, and `install_*/uninstall_*` legacy unit/symlink cleanup.
3. Keep negative packaging/import hygiene checks permanently.

---

## 3. Exit Criteria for `#43` (`refactor(g5)`)

`#43` stays **OPEN** until `L1` and `L2` merge into `main`, `ci.yml` and `nightly.yml` contain zero references to `argus.patch`, and the unmodified upstream `llama.cpp 1579b02` oracle harness passes parity checks on Linux CPU + available CUDA hardware.
