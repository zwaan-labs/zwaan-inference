# Changelog

## [0.1.2] — First Stable Release: Decode Recovery, Zero-Patch Fusions & T4 Validation (`2026-12-31`)

- **Stable Release Baseline:** First stable release (`Latest`; skips `v0.1.1-alpha.2`, preserves all historical tags/releases including `v0.1.0-alpha.2`). Built on the Rust-first control plane (`zwaan`/`zwaand`), zero-`libllama` C++17 native engine over unmodified GGML `1579b02545274244eb159d204218d8dfab37baf0` (`0` patches), frozen C99 ABI v1 (`47` core + `57` optional ext symbols, `SOVERSION=1`), stdlib-only Python SDK, and Apache-2.0 license.
- **Merged PRs (`28430dd` → `886e20c`, protected linear rebase history):**
  - Dependencies: `#145` (`e8ae807`, `thiserror 2.0.28`), `#143` (`4ed7eec`, `tokio 1.55.1`), `#144` (`0da2d1a`, `taiki-e/install-action 2.91.11`).
  - Performance & Correctness: `#146` (`052bd00`: `OPT-01` `ZwaanPolicySnapshot`, `OPT-02` `getrusage` benchmark split, hybrid GPU fixture update, `OPT-23` empty-`stops` UTF-8 decoder fast path), `#147` (`59294a0`: `OPT-07` `topk_moe` expand order, `OPT-08` native `ggml_dsv4_hc_pre_gated`/`hc_post`, `OPT-10` Q/K norm→mul→rope ordering), `#148` (`401230b`: `OPT-15` `ZWAAN_EXPERT_CACHE_OVERLAP=0|1` **default-OFF**, `OPT-17` serial-mode zero per-slot events, `OPT-03` QSA scratch reuse, `OPT-21` `last_mask_shadow_` delta upload, long-context `n_tokens > 1` `op_offload=auto` unlock).
  - CI & Test Fixes: `#149` (`b5372af`: `shell: bash` for `rocm-compile-only` nightly container step; `52969089460` PASS `20m28s`, AMD GPU runtime `NOT TESTED`), `#150` (`886e20c`: `head_dim/rope_dim=64` in `E1_GPU`/`mig_scope` fixtures; negative `head_dim=16` `Z77-FAOFF-01` test preserved).
- **Measured Tesla T4 Validation (`sm_75`, reused `0.1.1a1` GGML `1579b02` substrate, `3.51 / 3.85 CU`):**
  - `OLMoE-1B-7B Q4_0` ABBA (`4ed7eec` → `0da2d1a`, `27/27` SHA-256): prefill `2937.32 → 2974.39 tok/s` (`+1.26%`), decode `205.85 → 211.54 tok/s` (`+2.76%`; vs `llama.cpp 1579b02` warm `196.96` / cold `205.31`), `cpu_sys_ms` `42.53 → 0.21 ms` (`-99.5%`), **`64/64` token parity** vs `oracle` (base diverged at step 2).
  - `Qwen4-35B-A3B UD-Q4_K_M` 2K (`1w+3`, `31/31` SHA-256): **default `ov=0`** `9.20 → 15.92 tok/s` decode (`pp 52.36 → 53.89`, `rss 13.1 → 11.8 GiB`, `ec_hr 0.618 → 0.694`, `oracle 15.43 tok/s`); **opt-in `ov=1` (`default-OFF`)** **`24.69 tok/s`** (`+55.1%` vs `ov=0`, `sync_calls 5104 → 2584` `-49.4%`, `itl_p99 214.19 → 66.73 ms`, `3/3` trial hashes identical to `ov=0`).
  - Populated `LC-16K` (`16384` prompt, `n=1`): `pp 66.04 → 69.09 tok/s` (`+4.6%`), `dec 13.97 → 17.17 tok/s` (`+22.9%`), `rss 22.6 → 27.9 GiB` (`+5.3 GiB`).
  - Correctness, Safety & Smoke: `test_zwaan_z4_hybrid --gpu` **`639 PASS, 0 FAIL`**, `memcheck_z4_hybrid` **`0 errors`**, `memcheck_expert_cache_gpu` **`0 errors` (`462.2s`)**, `reused_substrate_integration_smoke` (`linux_x86_64` + `0.1.1a1` CUDA wheel, `16/16` SHA-256) **`ISOLATION_OK`, `SMOKE_OK`**, local `ASan/UBSan/LSan 14/14 PASS`.
- **Disclosed Limitations:** Long-prompt 16K prefill remains `~3.10x` slower than `llama.cpp 1579b02` (`69.09` vs `214.33 tok/s`); `oo_pp=1` at 16K raised host RSS by `+5.3 GiB` (`22.6 → 27.9 GiB`); token parity is distinct from bit-exact logit parity (step-0 Qwen4 `cand` `13:10.0067` vs `oracle` `13:9.6815`); `ZWAAN_EXPERT_CACHE_OVERLAP` stays **default-OFF**; TSan flags uninstrumented `libggml-cpu.so` spin-barrier/pause internals (zero Zwaan races); `#18` check-name spoofing mitigated via `all_external_contributors` (shared `integration_id: 15368` caveat remains); SM80/SM89/Blackwell, post-`beta.2` Windows CUDA, Metal, Vulkan, AMD ROCm runtime, Multi-GPU, `LC-8K`/`LC-32K` remain `NOT TESTED`. Full report: [`docs/releases/v0.1.2.md`](docs/releases/v0.1.2.md).

## [0.1.1-alpha.1] — Experimental Opt-In GLM Tier-B/C Elastic Memory (`2026-12-30`)

- **Opt-In Experimental GLM Tier-B/C (`default-OFF`):** Integrated single fixed bipolar physical backing slab shared between `PagedKvCache` and `ExpertCache` (`backing_allocations: 2 -> 1`) on top of `v0.1.0-beta.6` (`4598e9d`), preserving all `beta.6` fixes, unmodified upstream GGML `1579b02` (`0` patches), zero `libllama`/`libgomp`, and frozen C99 ABI `v1` (`47` core + `57` optional ext symbols; `0`-byte ABI diff in `include/`). Enabled only via `enable_glm_elastic=true` or `ZWAAN_GLM_ELASTIC=1`.
- **Fail-Closed Exclusions & QST Decision:** Declines multi-group `ExpertCache`, UMA, heterogeneous CPU-KV/GPU-EC, `z10f_hybrid`, unsupported KV dtypes, excessive alignment overhead, and speculative decoding (`SpecTx`) combinations. **QST split-tier co-execution is `NO-GO` (research-only) and excluded from the production engine** after Wave 4 confirmed the Tesla T4 CUDA `Q8_1` / CPU `Q8_K` seam (`q4_K max_abs=0.001478`, `q6_K vocab=151936 max_abs=0.001460` and argmax flip at margin `2.09e-4`).
- **Tesla T4 Physical Verification (`sm_75`, CUDA `13.0.88`, engine `c58e508`):** `compute-sanitizer` **`4/4 PASS`** (`0` errors/hazards, `321/321`, `NEG-12=4080`, `addr_changes=0`); live GPU ownership + `reacquire_buffers()` **`218/218 PASS`**; canonical OpenMP-free ASan/LSan/UBSan **`6/6 PASS`** (`lsan_verified=true`); canonical 2-thread TSan **`0` warnings**; real `OLMoE-1B-7B-0924-Instruct-Q4_0` **`24/24` exact parity** across pre/during/post resize (`EC->KV 2 MiB`, `KV->EC 864 MiB`, `6` mid-decode resizes `p50=102 us` / `p99=223.05 us`, `stw_fallbacks=0`).
- **Honest Trade-Offs (No Perf Optimization Claimed):** On the single `--n-ctx 512 --max-ec-slots 256 --gen-tokens 24` probe: `driver_vram_returned_bytes=0` (`922 MiB` internal reclaimable only), `peak_vram_mib` `1292.875 -> 1338.875 MiB` (`+46.0 MiB`), `committed_tok_s` `28.30 -> 25.39` (`-10.3%`, split static rebuilds `1 -> 5`, `ITL p50` `34.83 -> 30.44 ms`, `p99` `45.25 -> 170.34 ms`). Physically tested only on Linux `x86_64` + Tesla T4 (`sm_75`); SM80/SM86/SM89/Blackwell, Windows CUDA, Metal, and Vulkan untested. Full report: [`docs/releases/v0.1.1-alpha.1.md`](docs/releases/v0.1.1-alpha.1.md).

## [0.1.0-beta.6] — Zero-Patch GGML, 159-Arch Registry & Native Speculative Extension (`2026-12-29`)

- **Zero-Patch GGML `1579b02` (`D-04`):** Removed interim CPU-only `pr33386` patch (`f43162f`) with zero regression across dense CPU and MoE (`ZWAAN_CPU_REPACK={0,1,native}`).
- **159-Arch Registry & Gemma 4 / Looped FFN Safety:** Generic per-layer `feed_forward_length`, Gemma 4 double-wide MLP / PLE / shared KV, looped physical-vs-logical bounds hardening (`ff5a290`), full-row `ResultNorm (-1)` shared-KV prefill capture, attention mask dtype hardening, CPU-only repack offload guard, and atomic Z4K kernel call telemetry (`afc81a8`).
- **Transactional Scheduler & Capture Lifecycle:** Made `recreate_sched` transactional on allocation failure, preserved abort callbacks and node observers across flips, fixed GGML `gallocr` aliasing across dense/recurrent/hybrid/MoE builders, and validated ExpertCache env parsing (`ac5ca55`, `ea115fe`, `4f25cea`).
- **Optional `libzwaan_native_ext` (`57` Symbols) & Default-Off Experimental Guards:** Unified additive extension ABI (`include/zwaan_{encode,encdec,mm,spec,diffusion}.h`), Engram/PLE 3-tier budgeter & bounded async IO ring (`io_uring` OFF default), and **default-OFF** speculative decoding (`ZWAAN_SPEC_MODE_OFF`; N-gram, Native MTP, EAGLE-3, DFlash2, Gemma 4 Assistant). `ZWAAN_CPU_REPACK` and `ExpertCacheMode` also default to `Off`.
- **Verification & Disclosures (`HEAD:engine = eabe6c3b`, T4 gate `de694bcb`):** Colab Tesla T4 SM 7.5 (`CUDA 13.0`, engine tree `de694bcb`; `eabe6c3b` differs solely by a 1-line Apple Clang `static_cast<uint64_t>` in `engine/src/zwaan_spec_mtp.cpp:624`): ASan/LSan/UBSan **`12/12 PASS`**, zero-suppression TSan **`8/8 PASS`**, Release GPU **`13/14 PASS`** (`test_zwaan_expert_cache_gpu` P2 `max_abs=3.1941 > 2.5` root-caused via 4-way probe to SM 7.5 CUDA-vs-CPU `Q4_0`: `gpu_ref_vs_cpu_ref=3.4550`, `ec_all_vs_gpu_ref` `48/48` argmax, threshold kept untouched). Prior `6915ff8` SM 7.5 matched warm medians (`gen=64`): `Gemma-4-26B` `21.36 / 20.86 tok/s` vs `llama.cpp` `oo=0` `13.53 / 12.80`; `UD-Q4_K_M` `9.41 / 20.96 / 18.78`, `UD-IQ3_XXS` `13.29 / 15.43 / 11.49`, `UD-Q4_K_XL` `14.51 / 21.16 / 20.15`. Full disclosures and untested-platform scope in [`docs/releases/v0.1.0-beta.6.md`](docs/releases/v0.1.0-beta.6.md).

## [0.1.0-beta.5] — Z6: Performance, Safety-Floor Telemetry & Adaptive Placement (`2026-12-26`)

- **Zero-Patch Persistent CPU Thread Pool (Z6.7, `#98` / `e57ead51`):** Replaced disposable per-op `pthread_create`/`pthread_join` worker spawns under `-DGGML_OPENMP=OFF` with a per-context persistent `ggml_threadpool_t` (`ZWAAN_CPU_TP_POLL=5` default, adaptive `poll=0` at `n >= logical_cores`, zero GGML patches, zero `libgomp`). On RTX 3050 Ti 4 GB / `i5-11300H` (CUDA `13.5.79`), `Gemma-4-26B Q4_0` (`rp=0, ec_cap=400`, zero swap) reached `32.97–33.34` span / `33.93–34.42` warm tok/s (`+33.2%` mean vs `T0`, `+6.1%` mean vs GCC `libgomp`); `OLMoE moe-cpu` `49.67 -> 63.79` (`64.57` med); `Qwen4-35B-A3B` warm `8.39 -> 16.10 tok/s`; `Gemma-4-E4B` GPU `44.38 -> 49.98 tok/s` (`+12.6%`).
- **Expert Residency, Split-Tier MoE & Storage-Backed PLE (Z6.1–Z6.5, `#84`/`#89`/`#90`/`#91`/`#92`):** Delivered adaptive execution, zram-aware admission, routing ring, OLMoE pretokenizer fix (`#84`); VRAM hot-expert cache (`decayed LFU`) and split-tier MoE decode (`#89`); SWA ring KV, fused split decode, adaptive prefill, ExpertCache prefill reuse (`#90`); ISA probe, P-core affinity, parallel `CPU_REPACK`, mixed KV dtype (`hd>256`), MIT `llama.cpp` PR `#33386` `Q4_0` repack patch (`#91`); storage-backed PLE row cache, sorted `pread` I/O, and Qwen4 hybrid split decode (`#92`). `Gemma-4-26B` `nootxlm` `23.756` vs `llama.cpp 1579b02` `19.081` (`+24.5%`; A2 `stab_gates` `26.249` vs its own `R=19.955`, `+31.5%`), `19/19` through `32K`; `Qwen4-35B-A3B` `0.53 -> 15.13 tok/s` (`Z6.6`, `-1,934.0 MiB` RSS vs `llama.cpp`).
- **Stabilization, Safety-Floor Telemetry & Placement (Z6.6 `#95`, `#97`, `#99` / Issue `#96`):** Added refault-PSI guard, `MADV_COLD` + `MemFree`-gated repack reclaim (A2), hybrid IO zero-clear (`initcheck` `280 -> 0`), dynamic safety-floor telemetry (`safety_floor.rs`), shared multi-candidate planner (`planner/candidates.rs`), `bench_report/native.rs` unification (`native_inprocess` for `zwaan bench --share`), and policy-gated `q8_0` KV candidacy (`f16` default under `quality_mode="exact"`). **`ZWAAN_CPU_REPACK` remains default OFF.**
- **Release Workflow Parity & Z6 Final Report (`#100` / `293fc970`):** Applied `engine/patches/ggml-cpu-q40-repack-pr33386.patch` in `release-windows.yml` (CPU & CUDA jobs, `win-v1` cache key untouched) and `release-macos.yml` (`x86_64`). Verified `libggml-base.so.1` byte-identity between `GGML_CPU_ALL_VARIANTS=ON` and `GGML_AVX2=ON` from the same source path (`publish-pypi.yml` L233 unchanged). Reconciled `REPORT.md`, `z6-sprint-summary.md`, and `docs/roadmap/post-alpha-backlog.md`.
- **C99 ABI v1 & Disclosures:** Product version `0.1.0-beta.5` (PyPI `0.1.0b5`). `ZWAAN_ENGINE_ABI_VERSION = 1u`, SONAME `1.0.0` / SOVERSION `1`, **`47` exported `zwaan_*` symbols**, zero `libllama`, zero `libgomp`. `40 tok/s` / `500 tok/s` on `Gemma-4-26B` are **unmet Z6 stretch targets on this reference host, not mathematical impossibility**. Z6.7's `6/6` `0.0` parity (`z67_parity.jsonl`) is `n_pos=1`; separate `n_pos=32` suites appear in `provenance/`. Sanitizer gaps, CUDA `13.5.79` vs release `12.8` caveat, Windows/macOS CI-only status, and open issues (`#69`, `#94`, `#96`) are disclosed in [`docs/releases/v0.1.0-beta.5.md`](docs/releases/v0.1.0-beta.5.md) and [`docs/measurements/z6-final-report/REPORT.md`](docs/measurements/z6-final-report/REPORT.md).

## [0.1.0-beta.4] — Z5: Adaptive Execution, E1 D2D Recurrent Backups & Phase A Hardening (`2026-12-22`)

- **E1 GPU D2D Recurrent Shadow Backups (`ZWAAN_RECR_D2D_BACKUP`, default ON, `#27`):** Replaced per-step D2H recurrent transaction backups with GPU D2D shadow rows, GPU sync barriers (`sync_gpu_locked()`), `tier_epoch_` stale-plan rejection across migration, GPU shadow OOM fallback to host backups, and multi-chunk cancel rollback fix. Scoped RTX 3050 Ti 4 GB (SM 8.6, CUDA `13.5`) result on `Qwen3.5-0.8B-Q4_0`: decode `20.82 → 168.56 tok/s` (`8.10×`), prefill `1,161.6 → 4,691.4 tok/s` (`4.04×`), `32/32` bit-exact, `compute-sanitizer memcheck` `0 errors`.
- **Z5 Adaptive Execution Planner & DDR Sweep (`#29`):** Added `zwaan plan --adaptive [--probe-ddr] [--pcie-h2d-gbs] [--target-decode-tok-s]` and L3-exceeding multi-threaded DDR sweep (`i5-11300H`: `1 thr 17.62–20.01`, `4 thr 36.05`, `8 thr 36.14–36.71 GB/s`), checked-arithmetic resource accounting (`ple`, `kv`, recurrent shadow, QSA `kpool`, workspace, repack temp), `ImplementationStatus` gating unimplemented strategies, and fail-closed `ram_available_bytes == 0`.
- **Opt-In MoE Execution Levers (`E2`/`E4`, NOT default):** `ZWAAN_SCHED_OP_OFFLOAD=0` avoids hidden `26.5 GB` H2D copies on short `moe-cpu` prefills (`Gemma-4-26B pp=64`: `15.5 → 40.0 tok/s`, `-5.0 GiB` RSS, `32/32` bit-exact; crossover `pp ≈ 175`). `ZWAAN_CPU_REPACK=1` (`Q4_0`/`Q4_K` only; **`Q2_K` disabled**) adds checked allocation arithmetic, cgroup v2 / swap-pressure guards, and `exp_gpu_mib=0` classification (`Gemma-4-26B pp=256` post-reboot ABBA, `e4_post_reboot_pp256.jsonl`: `oo=0` `47.30/20.32 → 67.40/22.59 tok/s`, `oo=1` `61.14/20.74 → 66.24/22.08 tok/s`, `-206 MiB` VRAM).
- **Hardening & CI Provenance:** Fixed `#68` absent legacy `q4_0` KV default (`f16` on native, explicit opt-in preserved), hybrid multi-sequence migration scope & atomic KV rollback (`test_zwaan_z4_hybrid --gpu` `690/690`), `#48` CUDA cache `platform/macos.cmake` isolation + `--require-provenance` + post-build `--expected-*` checks with negative tests, opt-in CMake `ZWAAN_BUILD_TESTS=ON` header dep tracking, staged split release-tag ruleset policy (`29885886` untouched), and `#72` FerrousLLM source audit (`NOT_TESTED` Linux).
- **C99 ABI v1 & SONAME Unchanged:** Product version `0.1.0-beta.4` (PyPI `0.1.0b4`). `ZWAAN_ENGINE_ABI_VERSION = 1u`, SONAME `1.0.0` / SOVERSION `1`, **`47` exported `zwaan_*` symbols**, zero `libllama`.
- **Correctness, Memory & Verification Disclosures:** Pure-CPU matches `llama.cpp 1579b02` CPU `0.000e+00`, and `oo0_rp1 == oo1_rp1` `0.000e+00` (`8/8` steps); however, substantial hybrid-to-CPU oracle divergence remains on both non-repacked (`oo0_rp0` `cos=0.7332`, `oo1_rp0` `cos=0.7034`) and repacked (`oo0_rp1` `cos=0.6980`) paths. **`MOE_ROUTER_CASCADE` remains the current evidence-supported hypothesis (NOT conclusive proof of zero defect)**; acceptance criteria are not relaxed. `CPU_REPACK` duplicate residency (`24.4–25.2 GiB` RSS / `26.3–26.4 GiB` HWM on RAM-rich hosts, swap `1.6 → 768 MiB`) and hybrid numerical divergence are moved to **Z5.2**. Upstream `#34` (`910` retries), `#35` (FA FP16 accum), and `#36` (MMQ `initcheck`) remain tracked. Local Z5 tests ran on CUDA `13.5` / `libgomp` (not CUDA `12.8` / `-DGGML_OPENMP=OFF` release packages); Windows CUDA (`SM 7.5/8.0/8.9` & Z5), macOS Metal, and ROCm/HIP are compile-only CI / `NOT_TESTED`, and macOS CPU is hosted-CI only. Expect 1 cold Linux CUDA 12.8 cache rebuild on `main`. See [`docs/releases/v0.1.0-beta.4.md`](docs/releases/v0.1.0-beta.4.md) and [`docs/measurements/z5-baseline-post-reboot/REPORT.md`](docs/measurements/z5-baseline-post-reboot/REPORT.md).

## [0.1.0-beta.3] — Z4.5: Experimental macOS Support & Three-Platform Release Automation (`2026-12-22`)

- **macOS Native CPU Support (`arm64` & `x86_64`, `#67`):** Extended portable POSIX platform/residency/admission layers (`MADV_FREE`, `mincore`, `mach_task_basic_info`, `sysctlbyname`, `host_statistics64`, `kern.memorystatus_vm_pressure_level`), `@rpath`/`@loader_path` Mach-O builds (`.dylib` shared libs + CMake `MODULE` `libggml-*.so` plugins incl. Apple Accelerate BLAS), target-gated `libc` in `zwaan-core`, `DYLD_LIBRARY_PATH`, `ps` orphan cleanup, Python `.dylib` discovery, and `ru_maxrss` bytes→KiB normalization. Zero `libllama`, zero Metal linkage in core libs or CPU archives.
- **Experimental Metal Integration & Apple Silicon Unified Memory Foundation:** Added `zwaan_backend_dev_is_metal()` checking both `ggml_backend_reg_name` (`"Metal"`) and device name (`"MTL*"` / `"Metal*"`, fixing upstream `ggml-metal` `1579b02` `"MTL0"` classification), dynamic `integrated_uma` classification via `hw.optional.arm64` (never double-counting unified RAM + VRAM; treating `recommendedMaxWorkingSetSize` as advisory only), `ZWAAN_DISABLE_METAL=1` guard, and fail-closed `ZWAAN_DEVICE_BACKEND=metal` selection. Metal runtime remains **`EXPERIMENTAL` / `NOT_TESTED`** on physical Mac hardware (hosted paravirtual Metal failed closed with `ZWAAN_STATUS_UNSUPPORTED` on `FlashAttention` with `GGML_PREC_F32`).
- **Automated macOS CI, Release & Community Validation:** Added `.github/workflows/macos-ci.yml` (`macos-15` `arm64`, `macos-15-intel` `x86_64`, Linux-vs-macOS parity, fail-closed `macos-ci-gate`), `.github/workflows/release-macos.yml` (unsigned/un-notarized portable `.tar.gz` + `.sha256` + `BUILD_PROVENANCE.json`, tag/version check, dry-run path), `tools/packaging/build_macos_tarball.py`, `tools/validation/validate-macos.sh` (offline, privacy-safe), and `tests/cpp/test_posix_platform.cpp`.
- **Cross-Platform CPU Parity (`Qwen2.5-0.5B-Instruct Q4_0`, CI run `51020826225`):** macOS `x86_64` vs. Linux GCC is **bit-exact (`0.0`, `16/16`)** for both `fa=true` and `fa=false`; macOS `arm64` vs. Linux GCC is `16/16` (`fa=false`, max diff `0.50849`) and `12/13` matched-history (`fa=true`, max diff `0.678622`, step-12 near-tie margin `0.02244`).
- **Runner / Validation Fixes:** Fixed `tools/validation/run.py` `zwaan_context_reset_cancel` `restype=None` (void ABI symbol read garbage status on ARM64) and `golden_fixtures.rs` NEON-only Q5_K `mmap` safety fallback.
- **Scoped Follow-Ups (`#46`, `#68`, `#69`):** Resolved `#46` (structured `native_engine` doctor checks + unit tests), `#68` Gap 2 (doctor reports effective native KV dtype), and `#69` L1/L3/L5 (`pcie_max_bw_gbs` fallback, `test_win32_platform.exe` in `release-windows.yml`, `DeviceIoControl` error logging). `#68` Gap 1 and remaining `#69` items stay tracked.
- **Explicit Disclosures:** No physical Mac validation, no Apple Developer signing/notarization, no macOS PyPI native wheels yet. `macos-15-intel` retires Aug/Nov 2027. C99 ABI (`1u`, `47` symbols) and Linux/Windows `v0.1.0-beta.2` baselines/caches remain unchanged. See [`docs/architecture/macos-compatibility-matrix.md`](docs/architecture/macos-compatibility-matrix.md) and [`docs/installation/macos.md`](docs/installation/macos.md).

## [0.1.0-beta.2] — Native Windows x86_64 Support & Automated Portable Releases (`2026-12-22`)

- **Native Windows x86_64 (`Z4.4`, `#64`, related `#42`):** Added Win32 platform abstraction (`engine/include_internal/zwaan_platform.h`), deduplicated Unicode-safe Win32 DLL loader with strict 3-DLL CUDA 12 verification and CUDA 13.x coexistence, Rust `x86_64-pc-windows-msvc` support, Python DLL discovery, and WDDM GPU telemetry reconciliation. Zero `libllama`, zero bundled NVIDIA runtime DLLs.
- **Automated Windows CI & Release ZIPs:** Added `.github/workflows/windows-ci.yml` and `.github/workflows/release-windows.yml` (separate `-cpu.zip` and `-cuda.zip` + `.sha256` + `BUILD_PROVENANCE.json`, release tag/version consistency check, `win-v1` cache key hashing `tools/packaging/build_windows_cuda.cmd`, `150`-minute CUDA build timeout headroom).
- **Parity Tooling (`run_native_parity.py`):** Added `--teacher-forced`, `--compare-steps-dir`, and per-step top-1/top-2 margin reporting.
- **Version Alignment:** Product version bumped to `0.1.0-beta.2` (PyPI `0.1.0b2`); C99 ABI (`ZWAAN_ENGINE_ABI_VERSION = 1u`, `47` symbols) and SONAME (`1.0.0`) remain unchanged and decoupled.
- **Explicit Disclosures:** Windows CUDA physically verified on RTX 3050 Ti 4 GB (SM 8.6) with `Qwen2.5-0.5B-Instruct Q4_0` only (`SM 7.5`/`8.0`/`8.9` embedded, `NOT_TESTED` on Windows; non-Qwen2 Windows runs `NOT_TESTED`). Cross-OS CPU parity (`Qwen2.5-0.5B Q4_0`, teacher-forced vs Linux GCC): `15/16` (`fa=true`, step-12 margin `0.022440`, peak identical-history diff `0.675467`), `16/16` (`fa=false`), CUDA `16/16`. Intermediate layer/tensor tracing remains `PARTIAL`. See [`docs/releases/v0.1.0-beta.2.md`](docs/releases/v0.1.0-beta.2.md).

## [0.1.0-beta.1] — Native Multi-Architecture, Hybrid Recurrent State & Layer-Major MoE Streaming (`2026-12-20`)

- **Native Multi-Architecture Graphs (`Z4.1`/`Z4.1b`):** Added descriptor-driven dense and MoE graphs with zero `libllama` (`qwen2`, `qwen3`, `llama`, `gemma3`, `olmoe`, `gemma4` dense E4B + MoE 26B-A4B, plus `gemma4` raw UTF-8 BPE tokenizer). Verified real checkpoints on CPU, SM 8.6, and SM 7.5 (`0.000e+00` matched-config oracle parity where noted in `docs/architecture/z4-architecture-matrix.md`).
- **Hybrid Recurrent State, QSA & Heterogeneous Paged KV (`Z4.2`/`Z4.3`):** Added `DeltaNet`/`SSM`, `IMRoPE`, `HyperConn`, `QSA` (`kpool` + lightning indexer, fail-closed when unsupported), `PLE` dilated n-gram conv, `RecurrentStateStore` with atomic KV+recurrent prefix seal/fork/attach/migration/rollback, single tx backup deduplication, and `#52` heterogeneous per-layer `PagedKvCache`. Real `Qwen3.5-0.8B-Q4_0` verified (`VERIFIED_REAL_MODEL`, `0.000e+00` matched-shape on CPU/SM86; cross-shape STD drift `2.454e-01` explicitly disclosed). `Qwen3-Next` remains `VERIFIED_SYNTHETIC`.
- **Opt-In Layer-Major MoE Streaming (`Z4.3`/`Z4.3b`):** Added `NativeMoEStreamer` with bounded VRAM ring, dedicated async DMA transfer stream, event-based WAW/WAR/RAW guards, explicit `host_pin_budget_bytes` enforcement, swap/RAM pressure guard, and overflow-safe accounting. Default `MoEPlacementPolicy::Default` preserves resident execution when a model fits in VRAM.
- **Final Closure Audit Fixes (`d8f3db9`):** Single-source-of-truth `n_kv` passed from `eval_ubatch` into `eval_ubatch_layer_major`, `if (dev_total > 0)` live VRAM admission guard + `vram_pinned_bytes_alloc` reset on early `OutOfBudget`/`SwapPressure`, saturating `NativeMemoryEstimate::total_vram_required()` including `recurrent_state_bytes` + `qsa_kpool_bytes` sized to actual physical row capacity, and propagation/reset on any non-`Ok` overlapped prefetch status. Added focused regression checks (`46/46` OLMoE+streamer, `113/113` QSA, `compute-sanitizer memcheck 0 errors`).
- **C99 ABI v1 & Packaging Unchanged:** Zero diff in `include/` (`47` exported `zwaan_*` symbols, `ZERO_LIBLLAMA`, ABI version `1u`, SONAME `1.0.0`). Python `0.1.0b1`, Rust `0.1.0-beta.1`.
- **Explicit Limitations:** Real `Qwen4-35B-A3B` `pp=2080 > 2048` needle retrieval remains `NOT_COMPLETED` (31 GiB RAM host-limited; requires `>=48 GB` RAM); synthetic 32K QSA parity does not establish real-model 32K retrieval; `Qwen3-Next` remains `VERIFIED_SYNTHETIC`; `Gemma4-26B` bit-exact parity applies strictly to the tested matched plain-CPU config (`use_extra_bufts=false`); SM75 T4 validation is native parity only (not independent `1579b02` oracle parity); `Qwen4` performance targets remain unmet on PCIe Gen3 x4 + 4 GB VRAM. See [`docs/releases/v0.1.0-beta.1.md`](docs/releases/v0.1.0-beta.1.md).

## [0.1.0-alpha.5] — Native Continuous Batching & Adaptive Scheduler (`2026-12-20`)

- **Continuous Batching & Adaptive Scheduler (`Z3`):** Added stdlib-only `zwaan_core::scheduler` (8-state lifecycle, generation-safe `SeqSlot`, conservative upfront `ResourceBudget` admission, bounded HOL-skip FIFO queue, chunked prefill, mixed/staged batching, bounded output buffers + backpressure, anti-starvation step caps, per-request `RequestCancelHandle` in `zwaand`).
- **Additive C99 ABI v1 (`47` exported `zwaan_*` symbols):** Added read-only `zwaan_context_get_exec_stats` (`zwaan_exec_stats_t`, `112 B`); kept ABI version (`1u`), SONAME (`1.0.0`), and all `46` prior symbols unchanged (`alpha.4` C99 client verified).
- **Independent Adversarial Audit Fixes (`F-AUD-1`–`F-AUD-5`, `F-AUD-9`):** Fixed `recreate_context()` default `seq_id=0` leak, worker panic `submit()` deadlock (`WorkerExitGuard`), `conservative_output_reservation=false` KV over-commit & invalidation cleanup, `CancelOnFull` reclaimed-tail drop (500 ms drain grace), `output_buffer_capacity==1` watermark deadlock, `inprocess_http.rs` `max_tokens` saturating cast, and bounded `draining_tails` cap (`max_active_seqs * 4`, min `16`). Added `z3_audit_regressions` (`5/5`).
- **Verification & Disclosures:** CPU / SM 8.6 / SM 7.5 teacher-forced batch-order matrix passed with `0` Z3-vs-`alpha.4` mismatches (`solo_s0_vs_s2` fixed in Z3); SM 8.6 `memcheck`/`synccheck` + bounded SM 8.6/SM 75 `racecheck`/`memcheck`/`synccheck` `0` errors/hazards. Explicit non-blocking limitations: GGML FlashAttention FP16 accumulation (`#35`), MMQ `initcheck` (`#36`, CUDA path **not** `initcheck`-clean), long-prompt (`p=8000`) TTFT and `staggered` goodput trade-offs, Qwen2 dense only, `paged_kv=false` default, `Q4_0` KV experimental. Community credits: **Benny Labs** and **nootxlm**. See [`docs/releases/v0.1.0-alpha.5.md`](docs/releases/v0.1.0-alpha.5.md).

## [0.1.0-alpha.4] — Native Paged KV, Prefix Sharing & Heterogeneous Memory (`2026-12-19`)

- **Opt-in Heterogeneous Paged KV (`Z2`, `paged_kv=false` default):** Added generation-safe `BlockHandle`, `exec_pins`, exact `PrefixIdentity` verification, default tenant isolation (`"__private_seq_"` prefix reserved), full/partial-block copy-on-write (`COW`), direct slab-row scatter with contiguous slab-prefix view and dense `KQ_mask` (not true block-table paged attention), explicit sequence-to-sequence `zwaan_seq_fork_prefix` (automatic cross-request prefix caching remains internal-only), and strictly synchronous `zwaan_kv_migrate_seq` (`Gpu<->Host`) with checksum verification. Contiguous `NativeKvCache` remains default.
- **Independent Audit Fixes (`F1`–`F13`):** Fixed P0 migration-state overwrite in `release_block_locked` (`F1`), P0 `zwaan_context_create_paged` over-read before `validate_pod_in` (`F2`), atomic `rollback_seq_range` and `mig_pending`/`exec_pins` guards (`F3`), reserved `"__private_seq_"` spoofing guard (`F4`), nested private fork support and rollback (`F5`), post-migration checksum verification before committing/freeing source slot (`F6`), RAII `PlanGuard` in `eval_ubatch` (`F7`), `test_native_z2.py` GPU detection (`device_kind='discrete_gpu'`) and CI wiring (`F8`), nightly sanitizer CMake misconfiguration (`F9`), overwrite/migration invalidation semantics (`F10`), GPU+FA-scoped 256-row padding (`F11`), SDK `hasattr` guards and `checked_align_up_sz` + rotation buffer accounting (`F12`), and intra-batch pin-before-promote + error propagation (`F13`).
- **Additive C99 ABI v1 (`46` exported `zwaan_*` symbols) & Python SDK:** Added `zwaan_paged_kv_default_params`, `zwaan_context_create_paged`, `zwaan_seq_fork_prefix`, `zwaan_kv_get_paged_stats`, and `zwaan_kv_migrate_seq` while keeping all `41` prior symbols, struct layouts, ABI version (`1u`), and SONAME (`1.0.0`) unchanged (`alpha.3` client binary verified against `alpha.4`).
- **Validation & Multi-Trial Benchmarks:** Verified on Linux `x86_64` CPU, NVIDIA RTX 3050 Ti (`SM 8.6`), and Tesla T4 (`SM 7.5`), including `test_zwaan_paged_kv` (`440/440`), `test_zwaan_z2_integration` (`1043/1043`), real-byte-flip Z2.4 boundary controls (`6/6` SM86+CPU, `3/3` SM75 GPU), `probe_mig_exact` (`0.000000e+00` across `f16`/`q8_0`/`q4_0`), `probe_stress_10k` (`+0 KiB` RSS / `+0 MiB` VRAM across 50 recreates), TSan, ASan/UBSan/LSan (CPU), and `compute-sanitizer` (`4/4` tools on SM86, `memcheck` on SM75). See [`docs/releases/v0.1.0-alpha.4.md`](docs/releases/v0.1.0-alpha.4.md) and [`docs/development/z2-paged-kv-validation.md`](docs/development/z2-paged-kv-validation.md).
- **Explicit Scope:** Continuous batching (`Z3`), native Gemma 4/Qwen4 hybrid graphs (`Z4`), automatic cross-request prefix caching, and true block-table paged attention are not included in `alpha.4`. `Q4_0` KV remains strictly `EXPERIMENTAL`.

## [0.1.0-alpha.3] — Native Sampling & Multi-Sequence Execution (`2026-12-19`)

- **Native Stochastic Sampling (`Z1.0`):** Added independent per-sequence `Pcg32Rng` (zero global mutable state), `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, explicit per-sequence seed protection (`zwaan_seq_set_seed`), `stop_tokens` + `out_stopped` (`zwaan_sample_next_ex`), NaN/Inf sanitization, deterministic lowest-token-ID tie-breaking, UTF-8/stop-sequence `StreamTextFilter`, and preserved zero-D2H GPU greedy argmax fast path when greedy without penalties.
- **Genuine Multi-Sequence Execution (`Z1.1`):** Implemented single-graph `zwaan_eval_batch` over shared immutable weights (`NativeWeightModel`), explicit KV cell ownership (`(seq_id, pos)`), transactional rollback across microbatches, sequence lifecycle APIs (`zwaan_seq_create`, `zwaan_seq_destroy`, `zwaan_seq_reset`, `zwaan_seq_set_seed`), slot reuse, and cancellation-safe reclamation. Measured `B=4` aggregate batched decode throughput of `731.4 tok/s` vs `249.1 tok/s` serial on SM 8.6 RTX 3050 Ti and `794.6 tok/s` vs `243.3 tok/s` serial on SM 7.5 Tesla T4 (`Qwen2.5-0.5B-Instruct`).
- **Canonical Namespace Migration & Legacy Retirement Policy:** Migrated Rust crates (`zwaan-core`, `zwaan-cli`, `zwaand`), FFI bindings, native libraries, CLI/env precedence, CI workflows, Dockerfiles, and docs to canonical `zwaan`; recorded the [Permanent Legacy Retirement Policy](docs/architecture/zwaan-legacy-retirement-policy.md).
- **Z0.2 Cross-Hardware Matrix & Z0.3 Investigation:** Verified `54/54` matched-warm GPU controls bit-exact across SM 8.6 and SM 7.5 with `prefix_bytes_identical == True`; documented unresolved changed-shape CUDA logit drift and experimental `Q4_0` KV status; evaluated and rejected (`NO-GO`) the Z0.3 query-padding candidate after `-1.6%` to `-4.9%` decode regression without closing 24-layer drift.
- **Version Alignment:** Product version bumped to `0.1.0-alpha.3` (PyPI `0.1.0a3`); C99 ABI (`ZWAAN_ENGINE_ABI_VERSION = 1u`, `41` exported symbols) and SONAME (`1.0.0`) remain backwards-compatible and decoupled. See [`docs/releases/v0.1.0-alpha.3.md`](docs/releases/v0.1.0-alpha.3.md) for capabilities, explicit unsupported scope (no continuous batching, no paged KV, no native Gemma 4/Qwen4 MoE), and hardware scope.

## [0.1.0-alpha.2] — First Public PyPI Alpha (`2026-12-18`)

- Fixed `.github/workflows/publish-pypi.yml` missing `setuptools` on Python 3.12 host runners (`tests/test_import_hygiene.py`) so `zwaan-inference==0.1.0a2` and `zwaan-inference-cuda==0.1.0a2` publish cleanly via OIDC Trusted Publishing (`pypi` and `pypi-cuda` environments).
- Product version bumped to `0.1.0-alpha.2` (PyPI `0.1.0a2`); C ABI (`ZWAAN_ENGINE_ABI_VERSION = 1u`) and SONAME (`1.0.0`) remain unchanged.
- See [`docs/releases/v0.1.0-alpha.2.md`](docs/releases/v0.1.0-alpha.2.md) for release notes and physical GPU verification scope (SM 8.6 only; `75-virtual`, `80-virtual`, `89-real` compiled but `NOT TESTED`).

## [0.1.0-alpha.1] — Initial Zwaan Inference Alpha Tag (`2026-12-18`, Not Published to PyPI)

> **PyPI Notice:** PyPI publication did not occur for `v0.1.0-alpha.1` due to a missing `setuptools` test dependency in `.github/workflows/publish-pypi.yml` on Python 3.12 (Actions run `50256451503`). Tag `v0.1.0-alpha.1` is preserved unchanged; superseded by `v0.1.0-alpha.2`.

> **Product Version Reset (`ARGUS 2.6.0` -> `Zwaan Inference 0.1.0-alpha.1`):** Zwaan Inference starts its independent product version line at **`0.1.0-alpha.1`** (Git tag `v0.1.0-alpha.1`, Rust `0.1.0-alpha.1`, PyPI `0.1.0a1`). All historical ARGUS releases (`v0.5.0`–`v2.6.0`), tags, and benchmark evidence remain preserved unchanged. Binary C ABI version (`ZWAAN_ENGINE_ABI_VERSION = 1u`) and shared-library SONAME (`1.0.0`) remain strictly decoupled from product release versions.

See [`docs/releases/v0.1.0-alpha.1.md`](docs/releases/v0.1.0-alpha.1.md) for the full release candidate notes, supported model matrix, native vs. reference feature matrix, and reproducible benchmark commands.

### Added & Changed
- **Official Rebranding (`ARGUS` -> `Zwaan Inference`, under `zwaan-labs`):**
  - Added backend-independent public C99 ABI header [`include/zwaan_engine.h`](include/zwaan_engine.h) (`35` `zwaan_*` symbols, ABI v1, zero third-party types) and native-only CMake targets (`libzwaan_native_core`, `libzwaan_native_runtime`, `libzwaan_native_engine` with `-DZWAAN_BUILD_REFERENCE=OFF`, `$ORIGIN` RPATH, and zero `libllama` linkage).
  - Added canonical `zwaan` CLI and `zwaand` daemon binaries (removed duplicate compiled `argus`/`argusd` binaries in favor of optional symlinks in `scripts/install_zwaan.sh --with-legacy-aliases`), `ZWAAN_*` > `ARGUS_*` environment precedence (including `ZWAAN_KV_ROT_DISABLE`, `ZWAAN_NATIVE_GPU_ARGMAX`, `ZWAAN_NATIVE_ENGINE_LIB`), non-destructive `~/.config/zwaan` -> `~/.argus_runtime` fallback, and `scripts/systemd/zwaand.service`.
  - Introduced canonical zero-dependency `zwaan` Python package (`zwaan.NativeEngine`, `zwaan.ZwaanClient`, bundled `zwaan` / `zwaand` console scripts) distributed as `zwaan-inference` (`0.1.0a1`): Linux `x86_64` PyPI CPU wheel (`manylinux_2_28_x86_64`, AVX2, `ZERO libllama`, Apache-2.0 + GGML MIT via `THIRD_PARTY_LICENSES.txt`), disjoint CUDA backend plugin wheel (`zwaan-inference-cuda` referenced by the `[cuda]` extra via `tools/packaging/build_native_wheel.py --variant cuda`, owning exclusively `zwaan_cuda/_lib/libggml-cuda.so` with zero filename collision, zero file overlap, zero duplicate libs, and zero proprietary NVIDIA runtime redistribution), sdist fallback for unsupported platforms, dedicated PyPI README (`docs/packaging/pypi-readme.md` with absolute URLs), and dual-distribution OIDC PyPI Trusted Publishing workflow (`.github/workflows/publish-pypi.yml`, distinct `pypi` and `pypi-cuda` environments, zero API tokens).
  - Added canonical swan mascot branding assets (`assets/branding/zwaan.png`, `icon-{32..512}.png`, `social-preview.png`) and modular open-source documentation (`README.md`, `README_TR.md`, `docs/`, `CONTRIBUTING.md`, `AI_POLICY.md`, `AGENTS.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `GOVERNANCE.md`, `SUPPORT.md`).
  - Modernized GitHub Actions CI with SHA-pinned actions, Native Independence enforcement, `manylinux_2_28_x86_64` native wheel validation, safe effective-role PR policy automation, Issue Forms, and Discussion Forms.
- **Native Engine Milestones (`G0–G3` + `G3-P` Performance Sprint):**
  - Completed G0 correctness/cancellation/context-ownership/dynamic-admission/PCI-dedup gates, G1 native C ABI & Rust RAII bridge (`Send + !Sync`), G2 independent GGUF loader (`22/22` malformed-file security tests) & `ArgusBufferPool`, and G3 first zero-`libllama` end-to-end native inference on `Qwen2.5-0.5B-Instruct` (`F16`, `Q4_0`, `Q4_K_M`, `801/801` bit-exact stages, `72/72` KV tensors, `22/22` tokenizer parity, `10/10` attention/KV matrix, `60/60` safety tests, `85/85` weight tests).
  - **G3-P Native Optimizations:** Single-split pure-GPU decode with host 1-row embedding dequant and pinned async staging (`B1`), GPU-side `ggml_argmax` + finite guard with lazy on-demand full logits (`B3`), native Sylvester Walsh-Hadamard KV rotation (`P8`), and pressure-gated OS page-cache reclaim (`B5`).
  - **Verified Integrated Zwaan Native Performance (`Qwen2.5-0.5B-Instruct`, RTX 3050 Ti 4 GB vs. vanilla `llama.cpp` `1579b02`, `n=5`):** up to `331.8 tok/s` (`+11.5%` at `Q4_0` `256p`; `332.7 tok/s` at `15p` in G3-P C1), `+2.2%` to `+5.4%` even with full 608 KiB logits D2H every token, `~268 MiB` lower peak VRAM in tested `n_ubatch=512` `Qwen2.5-0.5B` runs (explained by `n_outputs=1` vs. `512` compute logits reservation), `1.30–1.55×` faster warm load, and `100%` greedy output hash parity ([`v3_integration_perf_gate.json`](docs/measurements/v3-integration/v3_integration_perf_gate.json)).

### Known Limitations (`v0.1.0-alpha.1`)
- Native zero-`libllama` execution currently supports **Qwen2 dense (`F16`, `Q4_0`, `Q4_K_M`)** with **greedy sampling only**; other architectures and stochastic sampling remain on the temporary reference adapter until G4.
- **`Q4_0` KV cache is experimental** (not default) due to unresolved small-model quantization drift on 0.5B even with Walsh-Hadamard rotation.
- AMD ROCm/HIP (`compile-only`), Apple Metal, NVIDIA Blackwell, and multi-GPU hosts are **untested** on physical hardware.

---

## 2.6.0 — 2026-12-06

### Added
- **P1 — Parallel Heterogeneous Exact Attention (HEA) + GPU LSE Merge (`3a2f7db`):**
  - Added unnormalized CPU K1 partial reduction (`argus_ggml_decode_partials_cpu` in `ggml_decode_attention.{h,cpp}`) and a numerically stable FP32 GPU log-sum-exp merge kernel (`merge_two_partials` / `argus_kind_merge_partials` in `ggml_split_attention.cu` & `ggml_cuda_external.cu`), eliminating the serial GPU→CPU `prior` stall and `out` H2D copy during KV overflow.
  - Extended `ggml_backend_sched` `hetero_overlap` (`ggml-backend.cpp`) to pre-copy ready `GGML_TENSOR_FLAG_INPUT` tensors (such as `attn_inp_kq_mask` on the first split layer) before asynchronous GPU pre-launch so 100% of split attention layers overlap concurrently with CPU K1.
  - Added dedicated HEA runtime telemetry & async CUDA event profiler buckets (`s1_parallel_calls`, `s1_serial_calls`, `hea_mode`, `hea_last_gpu_cells`, `hea_last_total_cells`, `hea_equilibrium_cells`, `hea_gpu_pre_hw_ms`, `hea_cpu_paired_ms`, `hea_overlap_upper_bound_ms`, `hea_overlap_launches_per_tok`, `hea_merge_hw_ms`) plus `ARGUS_HEA_PARALLEL=1|0` A/B toggle.
  - Added `float64`-verified parallel HEA kernel parity tests across F16, Q8_0, Q4_0, multi-token batches, masked host tails, single-chunk host blocks, and attention sinks (`4.89e-8`–`4.66e-7` max relative error).
- **P2 — Adaptive Bandwidth-Balanced HEA Cost Model & Dense VRAM Opportunity-Cost Planner (`8873141`):**
  - Added `argus_cache/csrc/argus_hea_planner.h` + `tests/cpp/test_argus_hea_planner.cpp`: hardware-aware cost model with online EMA bandwidth tracking selecting automatically between `gpu_only` (zero spill when KV fits), `parallel_hea`, `serial_s1`, and `cpu_k1`.
  - Upgraded Partial-GPU Dense placement (`rust/crates/argus-core/src/planner/dense.rs`): evaluates VRAM opportunity cost between full allocated `-c` KV (`>= 256 MiB`) and additional dense GPU layers (`>= +2` layers), unlocking compact S1 hot-mirror + Parallel HEA + extra GPU layers while leaving Full-GPU and UMA plans untouched.
- **One-Command Anonymized Shareable Hardware Benchmark (`argus bench --share`):**
  - Added `rust/crates/argus-cli/src/bench_report/{mod,sanitize}.rs` generating strictly allow-listed anonymous JSON reports (`argus.hardware_report.v1`) and copy-paste-ready GitHub Discussions Markdown cards (`--markdown`, `--json`, `--hardware-only`, `--out`).
  - Works in one command against either a running `argusd` daemon, a standalone `--model <path.gguf>` (auto-spawning and tearing down an isolated ephemeral `llama-server` with `ARGUS_DECODE_PROFILE=1` and preflight memory refusal), or `--hardware-only` (CPU/GPU/PCIe topology + DDR bandwidth probe).
  - Strictly offline (never auto-uploads) and strips local directory paths, usernames, hostnames, IPs, PCI bus IDs (including embedded iGPU BDF strings), host fingerprints, API tokens, and prompt/output text (unit-tested with zero-PII assertions).
- **Offline KAT VoC Paired Risk Evaluator (`9d848ce` / `122b45f`):**
  - Integrated `scripts/eval_kat_paired_risk.py` and `tests/test_eval_kat_paired_risk.py` (Clopper-Pearson paired K=2/4/8 risk gate).

### Fixed
- **P0 — Qwen4 Hybrid QSA Indexer (`mem_idx`) GPU Offload Under `-nkvo` (`4105e1c`):**
  - Fixed `llama-memory-hybrid-idx.cpp` dropping `mem_idx` (`80–160 MiB`) to CPU RAM under `-nkvo` (while DeltaNet `mem_recr` was already on `CUDA0`), which caused `164.2 MiB/tok` (`16K`) / `320.3 MiB/tok` (`32K`) PCIe H2D stalls. Budget-gated GPU `mem_idx` offload (UMA-safe, `ARGUS_IDX_GPU_OPT=0` preserves bit-exact CPU fallback) reduces H2D to `337.5 KiB/tok` (`486×–972×` less) and lifts `Qwen4-35B-A3B` (`f16` KV, `-nkvo`) from `9.90 → 23.42 tok/s` (`2.37×` at `16K`) and `5.93 → 22.94 tok/s` (`3.87×` at `32K`).
  - Suppressed spurious `"ARGUS KV disabled (MLA is unsupported)"` warning in `llama-kv-cache.cpp` when `offload == true`.
- **WebUI Live Stream Preservation Across Chat Switches (`a094582` / `c0a68a9`):**
  - Preserved live SSE generation state when switching chats mid-stream in `app.js`, switched token streaming to a single `TextNode` with final Markdown render on completion, and surfaced `/api/chat/stop` errors cleanly.
- **PyPI README Link Hygiene (`4ad81d6`):**
  - Converted relative links in `README.md` to canonical GitHub URLs and clarified `pip install argus-cache` SDK vs native runtime scope.

### Verified RTX 3050 Ti 4 GB Evidence & Honest Decisions ([full ledger](docs/measurements/v260-2026-12-06/SUMMARY.md))
- **P1 Parallel HEA (`s1_split_calls > 0`):** `+10.4%` to `+24.1%` over serial S1/K1 on `qwen2.5-0.5b` (`16K`, `12,074` prompt tok, `24/24` layers overlapped, bit-exact); `+4.4%` median / `+5.9%` peak (`11.17 → 11.66 tok/s`, `-9.63 ms/tok` `d2h_sync`, `5/5` global layers 100% GPU-overlapped, `82 → 72` splits/tok, bit-exact) on real 4 GB natural overflow `gemma-4-26B 131K f16` (`75,160` prompt tok).
- **P2 Dense VRAM Opportunity Cost & Phase-Sharing:** `tencent_UI-Mate-9B` (`32K f16`) gained `+20.6%` at `512` tok (`8.26 → 9.96 tok/s`) and `+54.5%` (`1.54×`) at `7,904` tok (`6.81 → 10.52 tok/s`, `s1_split=30`, `-14.4%` TTFT). `gemma-4-26B` `131K q4_0` phase-sharing remained bit-exact (`131,072/131,072` mirror, `19.29 tok/s`, `23.8–28.5 s` TTFT = `10.4×` vs Stock `-nkvo`), and `262,144` (`256K`) `q4_0` booted and ran at `21.29 tok/s` on 4 GB VRAM.
- **P3 Custom Cell-Level Mixed-Precision KV — Explicit `NO-GO`:** 8-policy evaluation (`Qwen2.5-0.5B`, `Gemma 4 E4B`, `Gemma 4 26B`) confirmed native `q8_0` (`53.1%` KV, `7/7 ExactGen`, `KL=0.0005`) and native `-ctk q8_0 -ctv q4_0` strictly Pareto-dominate custom `sink`/`recent`/`layer-sensitive` mixed-cell KV; not added to production runtime.
- **Repository Consolidation:** Merged verified branches, preserved experimental branches via annotated remote tags (`archive/experiment-qwen4-mtp-upstream` → `7b7a1947`, `archive/plan-local-documents` → `865a114a`), and removed all obsolete local/remote branches.

---

## 2.5.0 — 2026-12-06

### Added
- **Opt-In Auto Memory Config & Pre-Launch Memory Fit Refusal (`53388f0`, `ae1fe8a`, `c573c50`, `a73c70c`):**
  - Added independent `--num-ctx auto` / `"num_ctx": "auto"` (`ARGUS_NUM_CTX=auto`) and `--kv-cache-type auto` / `"kv_cache_type": "auto"` (`ARGUS_KV_CACHE_TYPE=auto`) controls plus `memory_fit_preflight` pre-launch budget checks ([`docs/auto-memory-config-experiment.md`](docs/auto-memory-config-experiment.md)).
  - Auto context searches from `min(ctx_train, 32768)` downward by halving on typed RAM/VRAM budget rejections without modifying explicit numeric contexts; Auto KV uses `llama.cpp`'s unquantized `f16` baseline and never silently downgrades to lossy `q4_0`/`q8_0` or overwrites an incompatible explicit KV codec.
  - Models that cannot fit usable VRAM + host RAM (or unknown architectures without a validated streaming plan) are rejected with concrete budget rationale **before spawning `llama-server`** (`backend_spawned = false` verified with instrumented stub tests).
- **Local Bounded Document Chat in Embedded WebUI (`888ed4f`, `d527f31`):**
  - Added memory-only bounded preview support for local **PDF** (via piped Poppler `pdftotext`, max 24 pages / 128 KiB stdout, 4 s timeout, Linux CPU/AS limits, no OCR), **XLSX** (stored cell values, sheet names & cell ranges, no formula/macro execution), and **DOCX** (main document headings & real paragraph numbers) in the WebUI attachment control (`docs/LOCAL_DOCUMENT_CHAT.md`, later removed with the legacy WebUI in Phase 0).
  - Hard 1 MiB file cap, ZIP part/expansion guards, `cache_prompt: false`, loopback-only no-proxy/no-redirect backend calls, zero `localStorage` persistence, zero chat-export inclusion, and automatic disabling of web tools for the document turn and subsequent turns in that chat.
- **Native OpenAI Function-Calling Web Search & SSRF-Hardened Fetch (`a28fac0`):**
  - Upgraded WebUI `/api/chat` web search to native OpenAI function calling (`web_search` + `web_fetch` tool loop, up to 4 rounds / 3 calls per round) so the model decides when to search and formulates context-aware queries across general web (Bing RSS), GitHub repositories (REST API + README), news (Google News RSS), and reference (Wikipedia/DDG), with `<untrusted_web_data>` prompt-injection delimiter neutralization.
  - Added SSRF-hardened `web_fetch` (`rust/crates/argusd/src/web_fetch.rs`) rejecting private/loopback/link-local/CGNAT IPs and pinning resolved IPs via `curl --resolve` against DNS rebinding. Strictly omitted (`tools` not sent) whenever a local document or private document chat is active.
- **Offline KV Placement Evidence Comparator (`2ebfa05`, `5426eaa`):**
  - Added [`scripts/compare_kv_tiers.py`](scripts/compare_kv_tiers.py) and [`docs/kv-tier-evidence.md`](docs/kv-tier-evidence.md) (updated with `-lv 4` so `llama-server` logs CUDA KV buffers) to verify equal-capacity and fixed-budget KV placement trials offline against `/props` telemetry and startup logs.

### Verified RTX 3050 Ti 4 GB Measurements & Honest Decisions ([full ledger](docs/measurements/v250-2026-12-06/SUMMARY.md))
- **Auto Memory Config (`Qwen4-35B-A3B`, MTP OFF, `lazy_mode="on"`):**
  - Explicit baseline (`32,768` allocated ctx, `70` / `3,923` measured prompt tok, `q4_0` GPU KV): `22.21` (pre) / `19.48` (post warm) `tok/s`, `3,318 MiB` peak VRAM.
  - Context-only auto (`num_ctx="auto", kv="q4_0"`): resolved `32,768`, preserved `q4_0`, **`20.50 tok/s`**, `3,318 MiB` VRAM, **bit-exact parity (`a45af7ddc9b10a3b`)**.
  - KV-only auto (`kv="auto"` → unquantized `f16`) on 4 GB Qwen4 spills via `-nkvo` (`k1_cpu_calls=100`), dropping decode to `5.93 tok/s` (32K, `3,620 MiB`) / `8.29 tok/s` (16K, `3,258 MiB`) — documented clearly so 4 GB Qwen4 users pair `--num-ctx auto` with explicit `--kv-cache-type q4_0`.
  - Small & varied GGUFs (`stories15M`, `qwen2.5-0.5b`, `gemma-4-E4B`): `auto/auto` launched cleanly across all 3 (where legacy fixed `131072 / q4_0` crashed `stories15M`), with bit-exact parity against stock `llama.cpp --fit on` and zero backend spawns on synthetic `1.2 TB` / `60 GiB` oversized metadata.
- **New Hot/Cold KV Policy — Explicit `NO-GO` (Not Enabled):**
  - Across **60 fresh-server RTX 3050 Ti trials** on `gemma-4-26B_q4_0-it` (`K=8`, `q4_0` KV, `seed=2026`), `native` remained faster on equal-capacity `8K` TTFT (`5,876.7 ms` vs `6,046.9 ms` `s1-same` / `6,055.4 ms` `s1-f16`, 9/9 bit-exact `99678da13eb9` on `4,171`-tok needle), while on fixed-budget `64K–131K` frontier (`15,388`-tok prompt), existing `s1-same` kept `p3_bufs=2` at `64K` and `100%` mirror coverage (`131,072/131,072` cells, `720 MiB`, **`23.71 s` TTFT = `3.96×` faster than `native` `93.81 s`**) whereas forced FP16 `s1-f16` degraded `64K` prefill `-15.5%` (`p3_bufs=1`) and shrank `131K` mirror coverage to `36.9%` (`48,384/131,072`, `+224 MiB` VRAM). No new runtime KV tier policy was enabled.
- **Local Documents & OpenAI Web Tools (Live Chrome CDP + `gemma-4-E4B`):**
  - Verified exact page/sheet-cell/paragraph references across real PDF, XLSX, and DOCX fixtures; 5/5 corrupt/empty-OCR/oversized/macro rejections; zero leakage into `localStorage`, new chats, exports, or non-local network requests (`15/15` loopback); clean stream cancel + recovery; and live OpenAI `web_search` tool execution on normal chats.

### Fixed
- **Auto Memory Switch Hygiene (`c573c50`):** Cleared stale `lora_scales`/`lora_paths` when switching models in auto-memory mode and guarded `api_switch_model` against treating the `AUTO_NUM_CTX` (`u32::MAX`) sentinel as an explicit numeric context.
- **KV Evidence Worksheet (`5426eaa`):** Added `-lv 4` to `COMMON` in `docs/kv-tier-evidence.md` so `llama-server` (`1579b02`) emits the `CUDA0 KV buffer size =` line required by `scripts/compare_kv_tiers.py`.

---

## 2.4.1 — 2026-12-05

### Fixed
- **NVML `dlopen`/`dlclose` `eventfd` Leak Causing `EMFILE` (`os error 24`) After ~84 min (`hw_discovery/providers.rs`):** Cached `libnvidia-ml.so.1` in a process-wide lazy `OnceLock<Option<libloading::Library>>` with `NVML_LOCK` serialization while preserving per-poll `nvmlInit_v2()` / `nvmlShutdown()` so D3cold sleep safety is maintained without repeated `dlclose` calls. Verified `0` leaked FDs (`delta_total=0, delta_eventfd=0`) across 100 NVML poll cycles and live `argusd` telemetry polling (fixing Waybar getting stuck on `ARGUS · LOAD` once `RLIMIT_NOFILE=1024` was exhausted).

---

## 2.4.0 — 2026-12-04

### Highlights — Qwen4-35B-A3B on 4 GB VRAM, Cross-Vendor UMM (R0–R4), & Release Hardening
- **Real 3-Shard `Qwen4-35B-A3B` (`32.90 GB` on disk) Live on 4 GB RTX 3050 Ti:** Runs at **`20.39–20.83 tok/s`** decode with **`16,384` allocated context capacity** (`37–56` tok measured multi-turn prompts), **`3,064 MiB` peak VRAM** (`730 MiB` free), **`10.99 GiB` PLE N-gram table kept lazy on SSD** (`20.0 GiB` initial SSD read, only `+40.8 MiB` paged during 3-turn chat + cancellation), clean cancellation recovery, and **`0.465 s` shutdown** (`0` coredumps).
- **Upstream `llama.cpp` Rebase (`1579b02545274244eb159d204218d8dfab37baf0`, `v1.1.1` / `b12977`):** Rebased unified `integrations/llama.cpp/argus.patch` with Day-0 `qwen4exp` + `--lazy-mode` + multi-shard GGUF + QSA sparse indexer KV accounting + sidecar `mtp-*.gguf` support.
- **Cross-Vendor Backend HAL & 5-Regime Universal Memory Manager (`R0..R4`):**
  - Added backend-neutral GGML HAL (`argus_backend.h`), CUDA/HIP Wave32/Wave64 runtime shim (`argus_gpu_runtime.h`), cross-vendor `hw_discovery/providers.rs` (D3cold-safe NVML, AMD `amdgpu` sysfs/hwmon, Vulkan ICD check, UMA `/proc/meminfo`), and 5-regime placement (`R0` CPU-only, `R1` 4–8 GB discrete, `R2` 10–24 GB partial GPU-MoE-first with GPU KV ON, `R3` 24–192 GB full-GPU zero host-spill, `R4` UMA disabling P3/S1 RAM→RAM copies).
  - Calibrated non-P3 QSA overhead (`350 MiB` vs physical `307.5 MiB` on RTX 3050 Ti) unlocking `16K–32K` GPU KV on 4 GB GPUs (`1.65×–3.04×` faster than `-nkvo` `K1` fallback).
- **Portability, Fingerprinting, & Joint Memory Admission (Phase III P0):**
  - Separated `--profile portable` (`build-<backend>-portable`, `-DGGML_NATIVE=OFF`, x86_64 AVX2 with AVX-512 explicitly OFF, multi-arch CUDA `75;80;86;89`) from `--profile native` (`-DGGML_NATIVE=ON`) in `scripts/build_backend.sh` and CI.
  - Emits `argus_build_fingerprint.json` (profile, CPU ISA, GPU arch, backend, compiler/runtime version, upstream commit, SHA256), hashed into `CalibrationKey` with a pre-launch CPU ISA host compatibility guard preventing cross-CPU AVX-512 `SIGILL`.
  - Added Joint Host RAM + VRAM Hard Admission Guard (`planner/mod.rs`, `command/mod.rs`) calibrated to Colab T4 `12 GiB / Swap=0` OOM limits (rejects over-committed host RAM / explicit `-ncmoe` or VRAM shortfalls before spawning `llama-server`).
  - Native VoC validates against true `llama_model_n_embd_out` (`8192` for 4-branch `qwen4exp`) and returns explicit `status: "unsupported_dim_mismatch"`, `projection_applied: false` fallback (never applies ad-hoc or random projections).
- **Opt-In Calibrated Adaptive MTP (`ARGUS_ADAPTIVE_MTP=0` Default OFF, Phase III P1):**
  - Calibrated single-layer MTP (`n_layer_nextn <= 1`, Qwen4-35B-A3B) to `n=1..2` bounds (`CODE/JSON: {1,2,2}`, `CHAT/MATH: {1,1,2}`), added per-`n` verification-duration (`verify_ms`) + effective `tok/s` net-benefit modulation alongside acceptance EMA, and blocked low-K (`moe_top_k < K_default`) + MTP by default (experimental override only via `ARGUS_MTP_ALLOW_LOW_K=1` or `argus_mtp_allow_low_k: true`) after L4 2×2 ablation proved `K=2` logit distribution-shift antagonism.
  - Auto-discovers sibling `mtp-*.gguf` sidecars and accounts for `+total_weight_mib + 64 MiB` VRAM when `--adaptive-mtp` is opted in on R2/R3 (`>=10 GiB` VRAM) while blocking 4 GB R1 GPUs from OOM.
- **AMD ROCm Headless Harness & Plan:** Added `scripts/rocm_headless_bench.sh` (`--dry-run` verified) and `docs/plans/rocm-mi300x-validation-plan.md` (Gates G1–G6) for separate physical MI300X validation when access arrives.
- **GGUF Parser & WebUI Responsiveness Fixes + Opt-In Web Search & Thinking Controls:**
  - Replaced kernel-flushing `BufReader::seek` + `stream_position` in `gguf_reader.rs` with userspace-tracked `pos` + `seek_relative`, eliminated uncached `match_mmproj_for_model` re-parses and exclusive write-lock holds in `/api/models`, and summed multi-shard disk sizes (`0.01 GiB -> 30.64 GiB` for 3-shard Qwen4), cutting `/api/models` latency from `~17 s` to milliseconds without blocking `/api/status` or `/api/chat`.
  - Fixed WebUI streaming UI freeze by removing `aria-live="polite"` from the message stream container, coalescing token/thinking DOM updates via `requestAnimationFrame` (~65 ms Markdown throttle), skipping mid-stream status timer ticks, fixing SSE `\r\n` & frame-boundary resets, and finalizing only the active turn without rebuilding the full conversation DOM.
  - Added per-turn `reasoning_effort` selector (`low`/`off`/`high`, forwarding `chat_template_kwargs.reasoning_effort` for Qwen4) and opt-in, zero-dependency Web Search toggle (`web_search: false` default OFF; uses native `curl` against `ARGUS_WEB_SEARCH_URL` SearXNG, `BRAVE_SEARCH_API_KEY`, or zero-key official public APIs — DuckDuckGo Instant Answer, Wikipedia MediaWiki, and Google News RSS — with prompt-injection framing).

### Verified Physical Hardware Measurements ([Phase I](docs/measurements/v240-2026-12-04/SUMMARY.md) · [Phase II](docs/measurements/v240-phase2-2026-12-04/REPORT.md) · [Phase III](docs/measurements/v240-phase3-2026-12-04/HARDENING_REPORT.md))
- **RTX 3050 Ti 4 GB (`R1 CUDA`, Driver `620.85.02`, CUDA `13.5`):**
  - `20/20` CUDA native regression suite PASS (`81.15 s`).
  - `Qwen4-35B-A3B` (3-shard `Q4_K_M`): `4,096` allocated ctx (`37–56` tok measured prompts) = `16.97–17.30 tok/s` (`2,980 MiB` VRAM); `16,384` allocated ctx (`37–56` tok measured prompts) = **`20.39–20.83 tok/s`** (`3,064 MiB` VRAM, `730 MiB` free, `0.465 s` shutdown).
  - Zero regression vs `v2.3.0`: Gemma 4 26B `22.75 / 36.25 / 50.81 tok/s` (`+9.4% / +8.3% / +11.4%`), Qwen 3.6 35B `29.71 / 41.27 / 54.65 tok/s` (`+14.5% / +8.3% / +11.9%`), RWKV-7 `103.58 tok/s`, Gemma 4 E4B `34.75 tok/s`.
- **A100-SXM4-40GB (`R3 CUDA`):** `Qwen4-35B-A3B` `32,768` allocated ctx: ARGUS Auto `98.07 tok/s` vs Stock `98.56` (`0.995×`, bit-exact parity, `20,900 MiB` vs `20,914.3` predicted `+0.07%`); MTP `n=2` reaches `113.5–137.4 tok/s` (`+26%..+50%` across 5 workloads); Long-Context **`55,112` measured prompt tok** inside `65,536` allocated ctx (`3,526.5 tok/s` pp, `needle_ok=True`, `21,248 MiB`); `-np 4` + 2 cancellations = `all_isolated=True`.
- **NVIDIA L4-24GB (`R3` + `R2 CUDA`):** `Qwen4-35B-A3B` `32,768` allocated ctx: ARGUS Auto `54.68 tok/s` vs Stock `50.99` (`1.07×` dec, `1.48×` pp2k, bit-exact); MTP `n=1..2` reaches `51.5–76.4 tok/s` (`+25%..+59%`); R2 `ncmoe=40→0` sweep confirms `431.9 MiB/layer` linear slope & `23.1×` pp4k scaling; Long-Context **`27,574` measured prompt tok** inside `32,768` allocated ctx (`2,111.5 tok/s` pp, `needle_ok=True`); `-np 4` cancel/KV `all_isolated=True`.
- **Tesla T4-16GB (`R2 CUDA`, `12 GiB` RAM, `Swap=0`):** `Qwen4-35B-A3B` `16,384` allocated ctx: `ncmoe=16, kv=GPU` (`13.73 tok/s`, `13,447 MiB` VRAM, `8,379 MiB` RSS) outperforms `ncmoe=14, kv=host` (`12.31 tok/s`, `14,271 MiB`) by `+11.5%` decode while saving `824 MiB` VRAM.
- **CPU-Only (`R0`) & Intel Iris Xe Vulkan (`R4 UMA`, Mesa ANV 25.2.8 `/dev/dri`):** Verified (`qwen2.5-0.5b` `56.21 tok/s` CPU, `56.61/55.53 tok/s` Vulkan UMA with `p3_ready=false, kv_mirror=0`, bit-exact parity).

### Known Limitations & Honest Hardware Status
- **AMD ROCm / HIP (`gfx942` / `gfx1100`):** **`COMPILE_VERIFIED / HW_PENDING`** — ROCm 6.3.3 `hipcc` compilation verified, NOT production-ready until physical MI300X gates pass.
- **NVIDIA Blackwell (`B200` / `RTX 50xx`) & Apple Metal:** **`UNTESTED`** on physical silicon.
- **Qwen4 P3 Layer-Major Prefill:** Intentionally **disabled** in C++ (`llama-context.cpp`) and Rust planner (`moe.rs`) after code-level audit proved 4 structural incompatibilities (no `argus_pass` layer slicing in `qwen4exp.cpp`, 4-branch `hc*n_embd` wide residual vs `1×n_embd` buffer, PLE `ubatch.token==nullptr` hash corruption on `il>0`, and missing `llama_memory_hybrid_idx_context::argus_seek()`).
- **Qwen4 Native VoC Gate:** Explicitly falls back (`unsupported_dim_mismatch`, zero projection) until an `8192`-dim gate is trained.
- **Stochastic MTP `N=32`-Seed Probe:** Coarse smoke check (`32/32` unique, zero mode collapse); small-sample `N=32` Wilson CI (`~7.7%` SE) and null TVD (`~0.15–0.30`) do not constitute high-power distribution equivalence proof.

---

## 2.3.0 — 2026-12-03

### Strategic Positioning
ARGUS transitions from a MoE-only tool to a **general-purpose, hardware-adaptive inference runtime** for Dense, Sparse MoE, Hybrid Attention+SSM/Recurrent, Pure SSM, Multimodal, and Embedding models on heterogeneous and memory-constrained systems, keeping MoE optimizations as architecture-specific modules.

### Added
- **Composable Model Capabilities & Universal Hardware Discovery (`5a3e8e6`):**
  - Replaced hardcoded model-family lists with metadata + tensor-topology `ModelCapabilities` (`AttentionTopology`, `RecurrentTopology` with exact O(1) F32 state sizing, `ExpertTopology`, `EmbeddingCapability`, `VisionCapability`, `QuantInventory`, `DetectionConfidence`).
  - Added Linux `hw_discovery` detecting physical vs logical cores, hybrid P/E topology, L1/L2/L3 caches, NUMA nodes, extended SIMD ISA, multi-vendor PCIe GPUs (clamped against parent PCIe root port wiring, e.g. RTX 3050 Ti laptop Gen3 ×4 `~3.2 GB/s`; Intel/AMD non-CUDA GPUs honestly classified with `cuda_usable=false`), NVML driver/temp/power, RAM/swap, and Linux PSI with strict D3cold protection.
- **Universal Memory/Placement Planner & Schema v3 Config (`2f52b2e`):**
  - Unified `PlacementPlan` supporting `FullGpu`, `PartialGpu` (`-ngl k`), `CpuOnly`, `HeteroMoe`, and `UnknownUpstreamFit` (`--fit on --fit-target`) for unrecognized upstream GGUF architectures.
  - Added VRAM-aware `mmproj` protection gate (`--no-mmproj-offload` CPU fallback) fixing the `mmproj -> p3buf=1 -> mmap` cascade, plus `--no-vision`, `--device`, `--ngl`, `--tuning-mode`, and `--quality-mode` flags with backward-compatible schema v3 config.
  - Auto-enables `--embeddings --pooling` strictly for dedicated embedding models (`nomic-bert`, `bert`, etc.) and removed legacy forced-embedding side effects during model switches.
- **Universal Auto-Tuner (`argus tune`), `CalibrationStore`, & Multi-Arch CLI/Gateway (`9b69f37`, `3e02ed9`):**
  - Added 10-field composite-key `CalibrationStore` (`~/.argus_runtime/calibration_store.json`) with atomic writes, `.corrupt.<ts>` quarantine recovery, strict `CLI > env > config > calibration > Safe` precedence, and backward compatibility with `p3_profiles.json`.
  - Added `argus tune` (`safe`, `fast`, `comprehensive` modes; quality-preserving `--quality-mode exact` default) with 64 MiB DDR bandwidth micro-probe, RAII ephemeral server teardown, swap-thrash (`>64 MiB`), thermal (`>=83°C` / `+12°C`), noise-limited, and `>=0.85×` prefill-regression safety gates.
  - Architecture-gated OpenAI `/v1/*` gateway: non-MoE models explicitly reject `moe_top_k > 0`, `moe_top_k_layers`, and MoE-only `argus_routing` (`fast`/`balanced`/`deep`/`hourglass`) with HTTP `400` (`unsupported_for_model_architecture`).
  - Multi-arch `argus bench` (`--mode auto|chat|embeddings`, `--check-parity`, swap/thermal/PCIe telemetry), enriched `argus doctor` / `argus inspect` / `argus list`, and capability-aware WebUI (hides MoE K selector on non-MoE models, displays architecture, placement, calibration, and Dense Level-2 `CPU MatMul`).
- **Native Systemd, Singleton Guard, & Pure-Rust Waybar Integration (`fa4fbc1`):**
  - Exclusive OS `flock(LOCK_EX | LOCK_NB)` singleton guard preventing duplicate `argusd` / `llama-server` instances.
  - Native `argus status --waybar` JSON output (5 states: `ready`/`generating`/`loading`/`error`/`stopped`, `500 ms` timeout, D3cold-safe, secret redaction, zero Python/`jq`) plus `argus-waybar-toggle` and `scripts/install_systemd_service.sh`.
- **C++/CUDA Hot-Path Generalization (`0ebde42`):**
  - Generalized `argus_dynamic_ram.cpp` to track host-resident `blk.<il>.*` weights on Dense/Hybrid models.
  - Added opt-in Level-2 Dense `GGML_OP_MUL_MAT` profiling (`cpu_mm_compute_ms`, `cpu_mm_calls_per_tok` verified live: `13.138 ms`, `169.0/tok` on `qwen2.5-0.5b` CPU) and `ARGUS_RS_GPU_OPT` hybrid-ISWA parity.

### Fixed
- **Native CUDA KV-Tier Shutdown Hang / Coredump (`0ebde42`):** Fixed all three root causes — explicit `argus_kv_shutdown()` / `argus_expert_cache_shutdown()` prior to CUDA backend destruction, single `kill(-pid, SIGTERM)` in `supervisor.rs`, and `KillMode=mixed` in `argusd.service` (eliminating double-`SIGTERM` immediate `exit(1)` mid-destructor). Measured shutdown improved from `>25.4 s` / `13.45 s + coredump` to `0.79–1.93 s` with `0` coredumps.
- **WebUI Hotfix (`2bee2af`):** Fixed `activeId` TDZ startup crash in `app.js`, hardened `loadChats()` against corrupted `localStorage`, and added content-hashed `?v=<ver>-<hash>` static asset cache busting in `webui.rs`.
- **Non-CUDA Safety (`0ebde42`):** `ggml_kv_tiers.cpp:cuda_backend()` now returns `nullptr` safely instead of throwing on CPU-only / non-CUDA builds.

### Verified Benchmarks & Honest Decisions ([full ledger](docs/measurements/v230-2026-12-03/SUMMARY.md))
- Measured **only** on RTX 3050 Ti 4 GiB + Intel i5-11300H (4P/8T) + 32 GiB DDR4 across 7 models / 6 architecture classes (`Embedding` `133.0 req/s`, `Pure-Recurrent` RWKV-7 1.5B `103.05 tok/s`, `Small Dense` Qwen2.5-0.5B `239.66` GPU / `56.82` CPU, `Attn+SWA-Dense+Vision` Gemma-4-E4B `39.95 tok/s` matching `--fit` `39.91` with 946 MiB `mmproj` on CPU, `Hybrid-Recurrent-Dense+Vision` UI-Mate-9B `8.23–8.70 tok/s`, and zero-regression `MoE+Vision` Gemma-4-26B `20.79/33.46/45.62` & Qwen3.6-35B `25.94/38.11/48.85 tok/s`).
- **Dense/Hybrid `CPU_REPACK` NO-GO:** Without P3 weight streaming, `--load-mode none --no-host` regressed Dense/Hybrid prefill `-19.1%` to `-60.2%` for `<= +4.5%` decode change; Dense/Hybrid `Safe` default remains `mmap`.
- **Physical P-cores vs SMT GO:** `-t 4` outperformed `-t 8` across all non-MoE architectures (`+11.2%` to `7.1×`).
- **Untested Hardware:** `>=8 GiB` GPUs, AMD ROCm, Intel/AMD Vulkan, Apple Metal, UMA, and Multi-GPU hosts have architectural abstractions only and remain **untested** (no performance claims made).

---

## 2.2.1 — 2026-12-03

### Added
- **P3 Adaptive Prefill (`7ed0825`):**
  - Default-ON `ARGUS_P3_COALESCE=1` (explicitly toggleable OFF via `ARGUS_P3_COALESCE=0` / `--p3-coalesce false`), collapsing redundant multi-ubatch DMA passes while preserving checkpoints, prefix reuse, SWA, multimodal, and KV state restore.
  - Separate hardware-agnostic out-of-box fallback policies (`CPU_REPACK` `min_tokens=512`, `mmap` `min_tokens=256`) with zero hardcoded laptop constants in source code.
  - Fingerprint-keyed K-aware P3 crossover calibration store (`~/.argus_runtime/p3_profiles.json`, `argus-core/src/p3_profiles.rs`) keyed by `(model, quant, hardware, load_mode)`. On RTX 3050 Ti 4 GB + i5-11300H, local calibration yields `1.01×–2.10×` (Gemma 4 26B `Q4_0`) and `1.06×–3.44×` (Qwen 3.6 35B `Q4_K_S`) across all 24 measured prefill points (`430–3,661` tokens, `K=8/4/2`); uncalibrated clean installs retain single-pass coalesced P3 gains (`~1.7×–1.9×` at `>=512` tokens) via safe fallback.
  - Gemma 4 2×2 P3 parity confirmed bit-exact (`0.000000` max logprob diff across 136/136 tokens between `p3_repack` and `p3_mmap`; `100%` factual and SWA multi-turn recall across `coal1`/`coal0`/`p3_off`).
  - `ARGUS_CUDA_GRAPH_EXT` remains default **OFF** (`0`) after Phase 4 proved `-5.29%` `K=2` regression on 4 GB single-stream heterogeneous decode.
- **OpenAI-Compatible Rust Gateway (`/v1/*`, `714fa59`):**
  - Added `/v1/models`, `/v1/models/{model_id}`, `/v1/chat/completions`, `/v1/completions`, and `/v1/embeddings` directly in `argusd` (scoped strictly to the supported subset documented in `docs/openai-compatibility.md`).
  - Full SSE streaming with `stream_options.include_usage`, mid-stream cancellation, `tools`/`tool_choice`, `response_format`, `stop`, `seed`, normalized `usage` accounting, per-request LoRA/K/VoC isolation, and zero silent parameter drops (HTTP `400 unsupported_parameter`).
  - Ephemeral `0600` `<runtime_dir>/backend.key` passed via `--api-key-file` to managed `llama-server`, returning `401 Unauthorized` on direct backend calls so Rust admission control cannot be bypassed.
- **Rust Control Plane Hardening (`d9307dd`):**
  - `(canonical_path, len, mtime)` GGUF metadata cache and `model_sig`/TTL LoRA registry cache in `argusd` with automatic invalidation on file update, `POST /api/loras`, and `POST /api/models/switch`.
  - Typed runtime knobs (`ubatch_size`, `voc_dir`, `cuda_graph_ext`, `decode_profile`, `p3_unrepack_threads`, `dynamic_k_policy`) with strict `CLI > Env > config.json > Default` precedence and explicit validation errors.
  - `argus start --wait [--wait-timeout]` with zombie-reaping early-exit detection, supervisor `ERROR` detection, timeout cleanup, diagnostic log tails, and byte-exact `config.json` rollback.
  - Model-agnostic `mmproj` family-token subset matcher (`model_registry.rs`), rejecting cross-size false matches (e.g. `12B` never matches `26B`).
  - Non-intrusive `benchmarks/quiet.sh` (pauses `0` desktop/IDE processes by default; opt-in `--allow-desktop-pause` strictly guards ancestor PIDs, PGID, SID, shells, and `language_server*`).
- **Permanent Default-OFF Diagnostics (`7ec761e`) & Native Rust `bench`/`profile`/`replay` (`e7e1d84`):**
  - Opt-in `ARGUS_EXPERT_STATS=1`, `ARGUS_EXPERT_TRACE=<path>` (binary `ARGETRC` v1), Level-2 `lm_head`/`logits_d2h`/`sample_ms` counters, `GET /argus/expert-stats`, `POST /argus/reset`, and `argusd` `GET /api/profile`.
  - Native Rust `argus profile`, `argus bench` (TTFT, prefill/decode tok/s, median/p95/IQR, peak VRAM/RAM, P3 sweep, profile saver), and `argus replay` (`2.66×–2.76×` faster than Python with verified parity `max_diff <= 0.02` on archived traces).
- **Verified Hardware & Known Limitations ([full report](docs/measurements/v221-2026-12-03/README.md)):**
  - Decode A/B/A through `argusd`: Qwen 3.6 `25.34 / 38.03 / 47.36 tok/s` (`-1.12% / -0.26% / -2.00%` vs `A_avg`), Gemma 4 `20.92 / 32.91 / 44.85 tok/s` (`-4.30% / -2.11% / -2.58%` with `45.5°C → 60.5°C` cold-start asymmetry); `64K` long-context check verified `100%` S1 GPU KV mirror and `0` OOM on both models.
  - Closed-mode `<1.5%` instrumentation perturbation gate remains `NOISE_LIMITED_CANNOT_PROVE_1_5PCT` on live-desktop thermal drift (`80–81.4°C`, `-8.5% / -11.7%`).
  - `>=8 GiB` GPUs and unified-memory hosts remain untested (no performance claims made).

### Removed
- Retired legacy Python benchmark/audit scripts (`benchmarks/{bench_argus,profile_decode,expert_trace_replay,phase4_*}.py`) and legacy runtime modules (`argus_cache/adapters/`, `argus_cache/voc.py`) after verified Rust parity (`-3,707` net lines). Python (`argus_cache`) is now exclusively the zero-dependency stdlib `ArgusClient` SDK plus canonical `argus_cache/csrc/` C++/CUDA sources.

---

## 2.2.0 — 2026-12-02

### Added
- **Native Rust Control Plane (`rust/crates/{argus-core,argusd,argus-cli}`):**
  - Full control-plane cutover to native Rust (`argusd` ~7.5 MB, `12.2 MiB` idle RSS, `0.30%` idle CPU; `argus` ~4.8 MB) with zero Python required at runtime.
  - Bounded GGUF & NPZ parsers with overflow/traversal guards, adaptive VRAM/RAM planner (`balanced`/`decode`/`prefill`/`coexist`), shape + base-fingerprint Multi-LoRA verification, and process supervisor (exponential backoff, crash recovery, graceful shutdown, orphan cleanup, failed model-switch rollback, `/props` capability negotiation).
  - D3cold-safe multi-GPU hardware telemetry (`sysfs` `0x10de` → dynamic `libnvidia-ml.so.1` NVML → `nvidia-smi` fallback → CPU-only) decoupled from HTTP hot paths with configurable polling (`telemetry_poll_secs`).
  - Axum HTTP/SSE API with localhost-by-default binding, optional Bearer token for remote bind, bounded queue/backpressure, mid-stream cancellation (`/api/chat/stop`), per-request LoRA isolation, and automatic KV invalidation on LoRA switch.
  - Embedded bare Ollama-style WebUI served directly by `argusd` (XSS-hardened Markdown renderer with Node XSS suite, code copy, Markdown export, quota-safe `localStorage` image handling, hardware/profiler drawer).
  - 13 native CLI subcommands (`start`, `stop`, `restart`, `status`, `plan`, `chat`, `web`, `list`, `ps`, `inspect`, `logs`, `doctor`, `version`) with `--json` output and interactive terminal chat (`/k`, `/lora`, `/model`, `/stats`, `/clear`, `/help`).
  - Install/uninstall scripts (`scripts/install_argus.sh`, `scripts/uninstall_argus.sh`), migration guide (`docs/MIGRATION_v2.2.md`), and GitHub Actions Rust CI + `cargo-audit` + `cargo-deny` (`rust/deny.toml`, `.github/workflows/rust.yml`).
- **Thin Zero-Dependency Python SDK (`argus_cache/client.py`):** stdlib-only `ArgusClient` for scripts and integrations (`dependencies = []` in `pyproject.toml`).
- **Phase 3 C++/CUDA Performance Optimizations (A/B Verified on RTX 3050 Ti):**
  - **`Perf-1` Opt-in CUDA Graph Capture (`ARGUS_CUDA_GRAPH_EXT=1`, default `0`):** allows CUDA Graph capture of `libargus` S1 & `tier_append` ops (`+2.3%..+4.8%` at `K=8`, `-2.0%..-2.5%` at `K=2`, `+8..18 MiB` peak VRAM, `100%` parity — kept opt-in).
  - **`Perf-2` `Q4_K_8x8` / `Q4_K_8x4` `CPU_REPACK` + Bit-Exact P3 Un-Repack:** exported `ggml_cpu_repack_q4_k_interleave()`, implemented `argus_unrepack_q4_kx8_strips()` (verified `cos = 1.0000000000`, `max_abs_diff = 0.0` on live Gemma 4 `UD-Q4_K_M` & Qwen 3.6 `Q4_K_S`), and added per-tensor byte-ratio (`>= 80%`) + ISA-safe planner gating (`Qwen 3.6 35B Q4_K_S` `K=8` **`20.30 → 26.75 tok/s`, `+31.8%`**, clean-tree combined **`29.5 / 41.9 / 52.2 tok/s`** and **`917.9 tok/s`** 7K prefill in `2,133 MiB` VRAM).
  - **`Perf-3` P3 2-Thread Parallel Strip Un-Repack:** default `2` threads on 4+ core hosts (`ARGUS_P3_UNREPACK_THREADS=1|2`), improving long-context prefill **`+5.2%`** on Gemma 4 `Q4_0` and **`+2.2%`** on Qwen 3.6 `Q4_K_S` at `0 MiB` extra VRAM (`narrow_pause` empirically regressed `-5.6%..-17.0%` and was pruned).
  - **`Perf-4` Native C++ VoC inside `llama-server` (`argus_cache/csrc/argus_voc.h`):** zero-dependency `.npz`/calibration loader via trusted startup `--argus-voc-dir` / `ARGUS_VOC_DIR`, `/props["argus"]["native_voc"]` advertisement, single-HTTP `"voc": true` chat routing with `99.5%` `K=2` KV reuse (`424/426`), `cache_n=0` clean escalation, and safe fallback on missing/mismatched gates.
  - **`Perf-5` Experimental Intra-Generation Dynamic K (default OFF):** opt-in `"dynamic_k_policy"` (`"post_think"` / `"confidence"`) with hybrid-K KV sentinel (`prompt_moe_top_k = -2`) preventing hybrid-K KV reuse by uniform-K requests.

### Fixed
- **R1–R8 Risk Closure:** SPDX `Apache-2.0` license format, `load_mode="auto"` & `vram_profile` preservation across model switches, per-request LoRA isolation, dynamic `0x10de` PCI D3cold scan (removed hardcoded `0000:01:00.0`), quota-safe WebUI `localStorage` with user notice, XSS-hardened Markdown URL sanitizer, legacy `p3_min_tokens: "auto"` config compatibility, and explicit `std::runtime_error` guard against unsupported concurrent/mismatched multi-context P3 cache use.

### Removed
- Removed obsolete Python control plane (`argus_cache/webui/`, `argus_cache/chat_cli.py`, `scripts/argus_service.py`, `scripts/argus_systemd_llm.py`, `scripts/run_argus_*.sh`, `fastapi`/`uvicorn`/`pydantic` runtime dependencies).

---

## 2.1.0 — 2026-12-02

### Added
- **`P0.5` GPU-Resident Hadamard `Q4_0` KV-Rotation (`llama-kv-cache.cpp`):** keeps `k_rot` / `v_rot` (`5.08 MiB`) on `CUDA0` when ARGUS GPU mirrors are active under `-nkvo`, reducing Gemma 4 26B decode graph splits from **`87 → 62`** (`31` CPU / `31` GPU) and restoring **`30/30`** heterogeneous overlap launches (`ggml-backend.cpp`).
- **`P0.6` `CPU_REPACK` (`Q4_0_8x8` AVX-512 VNNI / AVX2) + `ARGUS_HETERO_OVERLAP` & P3 Compatibility:**
  - Exported `ggml_cpu_repack_is_q4_0_8x8()` (`ggml-cpu.h`, `repack.cpp`), enabled `cpu_moe_decode` overlap for CPU-device repacked buffers (`llama-graph.cpp`), and implemented bit-exact streaming `argus_unrepack_q4_0x8_strips()` (`ggml_cuda_external.h`) verified against live `libggml-cpu` `CPU_REPACK` in `tests/cpp/test_ggml_decode_attention.cpp`.
  - Clean-tree RTX 3050 Ti decode on Gemma 4 26B `Q4_0`: **`22.52 / 35.50 / 48.10 tok/s`** (`K=8/4/2`, `balanced -ncmoe 30`) and **`23.28 / 37.18 / 49.17 tok/s`** (`decode -ncmoe 29`).
- **`P2` Double-Buffered Async P3 DMA (`ARGUS_P3_BUFFERS=auto|1|2`, `ggml_cuda_external.cu`, `ggml_layer_prefill.cpp`):**
  - Dedicated low-priority non-blocking `cudaStream_t dma_stream`, `2 × 2 MiB` pinned bounce ring, background staging worker (streaming `memcpy` or on-the-fly `Q4_0_8x8` un-repack), cooperative Copy-Engine yielding (`argus_expert_cache_dma_pause`) to eliminate single-copy-engine input-copy starvation, and strict on-demand `slot[1]` lease freed immediately in `argus_expert_cache_unload()` (`0 MiB` idle VRAM cost).
  - Clean-tree RTX 3050 Ti prefill at 4,766 tokens: **`450.19 tok/s`** (`mmap`, **`1.33×`**) and **`439.31 tok/s`** (`CPU_REPACK`, **`1.76×`** vs `p3buf=1`, **`+30.0%`** vs `v2.0.1` `mmap p3buf=1`) with **`12/12` greedy parity** across 547 / 2,366 / 4,766 tokens.
  - Exported `p3_buffers_active` and `p3_dma_overlapped_layers` in `GET /props["argus"]`.
- **`P1` Adaptive VRAM & RAM Budget Planner (`argus_cache/adapters/vram_planner.py`):**
  - 4 workload profiles (`balanced`, `decode`, `prefill`, `coexist`), `-nkvo` shared-arena accounting (`max(kv_mib, p3_mib)`), calibrated `+240 MiB` one-time GPU-MoE `MUL_MAT_ID` compute-buffer overhead, and RAM-gated auto `CPU_REPACK` (`--load-mode none --no-host` when `Q4_0` MoE fits with `>= 6 GiB` free RAM headroom).

### Fixed
- **Tied-embedding VRAM underestimation (`llama_server.py`):** `inspect_gguf_layout()` now tracks `has_output_weight` and only subtracts `token_embd` when a distinct `output.weight` exists (fixing a `577.5 MiB` underestimate on Gemma 4 26B).
- **CUDA `MATRIX_ROW_PADDING` allocation safety (`ggml_layer_prefill.cpp`):** `argus_expert_cache_bytes()` and P3 slot allocation now size and advance offsets by `ggml_backend_buft_get_alloc_size()` instead of raw `ggml_nbytes()`, preventing `GGML_ASSERT` / adjacent-tensor tail overlap when `ne0 % 512 != 0`.

---

## 2.0.1 — 2026-12-02

### Added
- **`P0` Zero-Perturbation Decode Roofline Profiler (`ARGUS_DECODE_PROFILE=1|2`):**
  - Non-overlapping host wall-clock decomposition (`graph_build_ms`, `event_sync_ms`, `h2d_copy_ms`, `d2h_copy_ms`, `d2h_sync_ms`, `gpu_pre_submit_ms`, `cpu_split_ms`, `gpu_split_submit_ms`, `final_sync_ms`, `other_host_ms`) + H2D/D2H byte counters in `ggml-backend.cpp` and `llama-context.cpp`.
  - Separate async CUDA hardware event ring (`256` timing-enabled event pairs in `ggml_cuda_external.cu`, resolved post-sync with zero mid-token stalls) reporting `gpu_pre_hw_ms`, `gpu_post_hw_ms`, theoretical **`overlap_upper_bound_ms`** (`min(cpu_split, gpu_pre_hw)`), and **`event_ring_overflows`**.
  - Level-2 (`ARGUS_DECODE_PROFILE=2`) opt-in CPU inner breakdown (`cpu_mmid_prep_ms`, `cpu_mmid_compute_ms`, `cpu_barrier_ms`, `cpu_other_ops_ms`) in `ggml-cpu.c`.
  - Exported under `GET /props["argus"]["profile"]` with `GET /props?reset_profile=1` reset hook and controlled VRAM-guarded benchmark harness (`benchmarks/profile_decode.py`).
- **`P3` Multi-LoRA Specialist Cassette Management (`argus_cache/adapters/lora.py`):**
  - GGUF metadata + base-model tensor name & matrix dimension compatibility verification (`verify_lora_compatibility`), rejecting same-architecture dimension mismatches (e.g., E4B vs 26B).
  - VRAM-gated multi-LoRA planner (`plan_multi_lora_scales`, max 4 adapters, KAT default active `1.0` and standby adapters `0.0` via `--lora-scaled`, config precedence over auto-discovery, zero hardcoded external repo paths — configure via `extra_dirs` / `ARGUS_LORA_DIRS`).
  - Bare WebUI cassette selector (`Base` + loaded adapters), serialized slot lock (`slot_lock`) + per-request `lora_id` isolation, and active cassette provenance in SSE `meta`.

### Fixed
- `llama_kv_cache::state_read_data()` now calls `argus_kv_mirror_refresh()` on restored host KV layers so ARGUS GPU mirrors stay coherent across prompt-cache and checkpoint restores (`--no-kv-offload`).
- `server-context.cpp` now calls `slot.prompt_clear()` (instead of `slot.prompt.clear()`) on LoRA change so KV memory and `prompt_moe_top_k` state clear atomically.
- `voc.py` `/apply-template` now sends `chat_template_kwargs` instead of ignored `extra_context` (raising `preserve_kv` reuse to `664/666`, `99.7%`).
- `argus_service.py` now includes loaded LoRA VRAM footprint in `extra_vram` budget calculations.
- Removed unbacked external numeric claims from `README.md` / `README_TR.md` / `docs/architecture.md`; all reported numbers now trace directly to local `docs/measurements/` or `tests/`.

---

## 2.0.0 — 2026-12-02

### Added
- **Single-pass KV-preserving VoC (`preserve_kv`)** in `llama-server` (`/embeddings`): saves an `end-1` SWA-safe checkpoint and retains slot KV across matching `moe_top_k` requests, eliminating double prefill on easy/aleatoric turns while strictly invalidating cached KV on `K` escalation (zero `K=2 -> K=8` contamination).
- **Per-layer dynamic `moe_top_k_layers`** (`llama_set_argus_moe_top_k_layers`, up to 128 layers) in `llama-graph` and `llama-server` for per-layer active expert schedules (e.g. hourglass `[4, ..., 8, ..., 4]`).
- **Gemma 4 `ARGUS_HETERO_OVERLAP`** in `src/models/gemma4.cpp`: overlaps GPU dense shared MLP (`cur_mlp`) with CPU routed MoE experts (`cur_moe`).
- **Pure-NumPy VoC runtime (`argus_cache/voc.py`)** and **launcher support** (`--lora`, `--no-mmproj-offload` auto VRAM guard, `--embeddings --pooling last`, `--no-warmup`) built around `ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1`.
- **Bare Ollama-style chat WebUI (`argus_cache/webui/`)**: minimal local chat frontend (`index.html`, `app.js`, `styles.css`) with streaming, collapsible `<think>`, routing selector (`Auto VoC` / `K=2` / `K=4` / `K=8` / `Layer Profile`), LoRA toggle, and live VRAM/RAM/K telemetry.
- **Controlled hardware A/B benchmark (`benchmarks/bench_argus.py`)**.

### Fixed
- **P3 layer-major prefill under `--embeddings --pooling last`:** P3 is no longer silently disabled when `llama-server` runs with `--embeddings --pooling last`; `build_pooling` skips intermediate layer passes cleanly.
- **Dynamic RAM Watchdog under standalone `ARGUS_AUTO=1`:** `argus_moe_init_host_experts` now starts the 512 MiB hysteresis watchdog under both `MADV_RANDOM` and `MADV_NORMAL` (restoring `MADV_RANDOM` after warming active pages).
- **Minimal P3 KV mirror re-attach:** `argus_kv_mirrors_attach()` now tracks populated `active_cells` per KV tensor and syncs only `[0, active_cells)` instead of full mirror capacity; `llama_kv_cache::clear` resets the watermark via `argus_kv_mirror_clear()`.

### Removed
- Consolidated repository onto a single `main` branch (`v0.8-dev` merged fast-forward and removed).
- Purged legacy `experiments/` (30K LOC), old `plans/`, pre-v0.8 `benchmarks/` and measurement clutter, the bloated 12K-line Studio/Hermes/Study/OCR/Waybar stack, dead `llama.cpp-v050` split-binary paths, and unused hardcoded `argus_evaluate_moe_cost()` in `argus_hetero.h`.

---

## 1.0.1-moe-topk — 2026-12-02
- Synced `.github/workflows/packaging.yml` `LLAMA_CPP_REV` to `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` and added CI revision drift test in `tests/test_import_hygiene.py`.

## 1.0.0-moe-topk — 2026-12-01
- Unified `llama.cpp-next` (`5bacb7c`) + `libargus` (`argus.patch`), per-request runtime dynamic `moe_top_k`, looped-MoE priority RAM pinning (`inkling2_loop`), `/props` `"argus"` telemetry, and dirty-mirror file-backed slot restore refresh.
