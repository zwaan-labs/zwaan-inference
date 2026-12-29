# Z7 Sprint Summary (Z7.0–Z7.6, Dependabot & Closure)

- **Integrated `origin/main` code HEAD:** `57b5dee85dfd394fdd8574f6e0da45fd6743fd4b` (base `v0.1.0-beta.5 @ d0ec16d6cce2a7ca763b5f9b88feaf78dd6d91f1`; `27` linear commits across Phase A Dependabot + Phase B Z7 PRs `#103`–`#108`)
- **Full report & provenance:** [`docs/measurements/z7-final-report/REPORT.md`](../measurements/z7-final-report/REPORT.md) (`SHA256SUMS.txt` 10/10 verified)
- **Architecture contracts:** [`docs/plans/z7-architecture-contracts.md`](../plans/z7-architecture-contracts.md)
- **Canonical roadmap & release gate:** [`docs/roadmap/post-alpha-backlog.md`](../roadmap/post-alpha-backlog.md) · [`docs/roadmap/release-strategy-v3.md`](../roadmap/release-strategy-v3.md)
- **Related issues:** `Fixes #94`; `Refs #96` (remains **OPEN**), `#45`, `#30`, `#31` (deferred)
- **Status:** **`CONDITIONAL GO`** for Z7 integration — **awaiting user approval before starting Z8, Z10, or cutting any release.**

## 1. Merged Pull Requests (Normal CI + `--rebase`, Zero `--admin` / Zero Bypass)

### Phase A — Dependabot Maintenance (`origin/main @ 856dccc`, `0` stale remote `dependabot/*` branches left)

| PR | Commit | Scope | CI / Notes |
|---|---|---|---|
| `#86` | `7f8e7aa` | `taiki-e/install-action` `2.91.3 -> 2.91.7` (`nightly.yml`) | Normal CI green |
| `#88` | `06d453c` | `dorny/paths-filter` `3.0.4 -> 4.0.3` / `node24` (`ci.yml`) | Normal CI green (`16/16`) |
| `#87` | `b6ec6f7` | `libc` `0.2.191 -> 0.2.192` (`rust/Cargo.lock`) | `xcode-27` fallback run `51932470496` after `macos-15` capacity cancels |
| `#85` | `856dccc` | `tokio` `1.54.2 -> 1.55.0` (`rust/Cargo.lock`) | Normal `macos-15` `19/19` green |

### Phase B — Z7 Functional PR Stack (`origin/main @ 57b5dee`)

| PR | Branch | Merged HEAD | Key Capability Delivered |
|---|---|---|---|
| `#103` | `z7/pr1-foundation` | `1eb7cb4` | Z7.0 splits (`telemetry.rs`, `scheduler/core.rs` `<1000L`), topology-aware `ContextParams::default()`, SMT/flat/cgroup tests, `Fixes #94`, `Refs #96` canonical planner + CUDA-init delta + Optimus D3cold guard (`xcode-27` fallback `51939038152` after `macos-15` capacity cancel `160579319266`) |
| `#104` | `z7/pr2-paged-kv` | `7d1eef1` | Z7.2a G4 Paged KV caps, mixed dtype, SWA reclaim, compaction, `model_info`, `#205` cgroup fix, `4081a82` no-RSS cached `pread_exact` digest + `#56` identity correctness guard, CI/nightly sanitizer list update (`Refs #30`; normal `macos-15` `21/21` green incl. ASan/UBSan/LSan/TSan) |
| `#105` | `z7/pr3-native-serving` | `410edc5` | Z7.1 `zwaand` native serving readiness: `/ready`, `X-Request-Id`, disconnect cancel, `504` timeout, graceful drain, `429`+`Retry-After`, `/api/models/unload`, auth/limits, lock-free `/metrics`, fail-closed paged KV guards (`Refs #45`; normal `macos-15` `19/19` green) |
| `#106` | `z7/pr4-adaptive-scheduler` | `022a475` | Z7.3 hardware-adaptive scheduler, seqlock `SafetyFloorHeadroom`, dynamic chunked prefill, aging fairness, safe preemption + hybrid guard, synthetic `4–80 GB`/UMA/CPU matrix (normal `macos-15` `19/19` green) |
| `#107` | `z7/pr5-prefix-cache` | `2bd8e15` | Z7.4a zero-ABI Radix prefix cache, 12-field compatibility key, strict tenant isolation, pressure eviction, split-node fallback fix (`Refs #30`; normal `macos-15` `19/19` green) |
| `#108` | `z7/pr6-closed-loop` | `57b5dee` | Z7.5 cross-OS/UMA telemetry, `ClosedLoopController` hysteresis/dwell, `zwaand` post-init placement reconciliation & `ClosedLoopBridge` wiring (`Refs #45`, `Refs #96`; normal `macos-15` `19/19` green) |

**Experimental branch kept unmerged:** `sprint/z7.0-ple-experiment @ f2b3614` (env-gated `ZWAAN_PLE_CONT=1` reconstruction aligned with `ggml-org/llama.cpp#31793`; original `8290bd3` absent locally and on `origin`) — verdict **`CONDITIONAL / OPT-IN GO` for Z7.x**, **`NO-GO` for `v0.1.0-beta.5`**.

## 2. Headline Verified Outcomes

- **Immutable contracts preserved:** `47/47` frozen `T zwaan_*` C ABI symbols (`LC_ALL=C` exact match), `ZERO_LIBLLAMA_ZERO_LIBGOMP` on all shared libraries and live `/proc/<pid>/maps`, zero new GGML patches *(reconciled in Z10-B/Z10-F: local Z7 benchmarks ran against unpatched `ggml-base`, while pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch` remains `INTERIM_RETAINED` in CI/release CPU builds and `scripts/build_backend.sh:162` under `D-04`/`Z10B-40`)*, `v0.1.0-beta.5` release untouched.
- **Z6 vs Z7 matched single-request gate:** `7/7` cells with zero throughput/prefill regressions (`dec -0.86%..+16.59%`, `pp -0.37%..+51.81%`, all `7` greedy exact match); `4/4` C ABI teacher-forced parity cells at `max_abs=0.0`, `worst_cos=1.0`, `worst_kl=0.0`.
- **Z7.2 `RssFile` regression eliminated (`4081a82` / `4d79218`):** 3-way 7-metric check returned all GPU/partial models within `0.1–0.5 MiB` of Z6 `RssFile`, and `gemma4_26b_moe_cpu` dropped from `13.1 GiB` (warm pre-fix) / `8.9 GiB` (single-trial) to **`7773.5 MiB`** (Z6 `7450.3 MiB`). Bounded `4 × 4 KiB` sampled fingerprints are strictly separated from `verified_model_sha256` (`sampled-fp-v1:<hex>` + per-instance `instance_scoped_id`).
- **GPU paged-KV prefix-fork parity:** Matched-prefix-shape `zwaan_seq_fork_prefix` under Flash Attention is **bit-exact** (`max_abs=0.00000000`, `cos=1.0`, `KL=0.0`, `16/16` top-1) both with slab holes (`16..18`) and without; `gpu_chk0` fork overhead is `0.049 ms` (`7.96 vs 22.02 ms` total TTFT).
- **Live native `zwaand` serving & 75s soak:** `c=4` **`478.90 tok/s`** contiguous / **`470.59 tok/s`** paged (`100%` goodput), `11.71 ms` disconnect cancel, verified real **`HTTP 504`** (`5022.5 ms`, `timed_out_total=1`, `active_after=0`), `429 + Retry-After: 1`, `401/413/400/501`, `5/5` switch/unload (`0 MiB` VRAM leak), `75s` soak (`1,484` ok, `156` intentional aborts, **`0` errors**, **`445.74 tok/s`**, `1640 == 1640` reclaim, `swap_delta = 0.0 MiB`, `det = true`).
- **Sanitizers & Rust workspace:** `ASan+UBSan+LSan` (`465/0` `test_zwaan_z72_paged_kv`, `143/0` `test_zwaan_z4_architectures`, `101/0` `test_zwaan_repack_loader`), `compute-sanitizer --tool memcheck` (`394/0` & `485/0`, `0` errors), Rust `fmt` + `clippy -D warnings` + `180/180` workspace tests passing.

## 3. Honest Hardware Boundaries & `NOT_RUN` Disclosures

- **Physical host:** NVIDIA RTX 3050 Ti Laptop (`4 GB` VRAM, local **`CUDA 13.5.79`** vs release CI **`CUDA 12.8`**), `i5-11300H` (`4C/8T`, `libggml-cpu-icelake.so`), `31.12 GiB` DDR4.
- **Synthetic-only (`synthetic_test`):** `discrete_8gb`, `12gb`, `16gb`, `24gb`, `48gb`, `80gb`, and `uma_unified` policy scaling tests verify non-hardcoded scaling and zero UMA double-counting — **zero physical throughput claims**.
- **`NOT_RUN`:** physical `8–80 GB` discrete GPUs (`c=8/16/32`), Apple Silicon Metal, Vulkan, AMD ROCm/MI300X, local CUDA `12.8`, G4 MoE native `zwaand` serving (intentionally fail-closed), HTTP cross-request prefix reuse (private-by-default `isolation_domain=None`), and Benny Labs §9.3 4-way expert-residency generalization validation.
- **TSan disclosure:** Prebuilt unpatched `libggml-cpu-*.so` plugins are not TSan-instrumented; full cross-plugin C++/GGML TSan is `NOT_RUN` (pure-Rust seqlock/concurrency stress tests pass).
- **Aspirational targets:** `40+` decode tok/s and `500+` prefill tok/s on large MoE models remain aspirational targets (not Z7 closure gates), queued for revisit in Z10.6.

## 4. Open Issues, Deferred Items & Technical Debt

- **Open issues:** `#96` (kept **OPEN**, `Refs #96` only), `#45`, `#30`, `#31` (persistent disk KV/hybrid serialization, deferred), `#68`, `#69`, `#71` (physical Metal), `#81` (Windows NTFS flake), `#18` (`pr-policy` hardening).
- **ABI-approval-gated (deferred):** `[ABI-APPROVAL-NEEDED #1]` async request-level DMA migration across C ABI; `[ABI-APPROVAL-NEEDED #2]` C ABI `isolation_domain` / `attach_cached_prefix` / `seal_seq_prefix`.
- **File-size watchlist (`<1000L`):** `engine/src/zwaan_qwen2_lifecycle_seq.cpp` (`992L`) and `engine/src/zwaan_gguf_loader.cpp` (`966L`) — split before further growth.
- **Minor follow-ups:** `ram_reserve=99999` / `vram_reserve_mib=999999.0` CPU-only fallback (`READY_UNEXPECTED` vs fail-closed probe expectation); non-FA (`flash_attn=false`) masked-hole reduction drift (`B_matched_prefix_fa_off`, `15/16`, `max_abs=0.4457`); `serving_ext.rs` `scrub_text` whitespace-split nit and `in_domain != out_of_domain` digest assertion; `zwaand_matrix_summary.json` raw ANSI fragments.
- **Queued backlog (not started):** **Benny Labs §9.3** expert-residency generalization validation; **Z10** (`Z10.0`–`Z10.6`) global architecture consolidation; **Permanent External Hardware & Architecture Validation Gate** (`docs/roadmap/release-strategy-v3.md §5`).

## 5. Z7 Decision

**`CONDITIONAL GO`** — Z7.0–Z7.6 + Dependabot PRs are cleanly integrated and verified on `origin/main @ 57b5dee` (pending PR 7 closure docs). Conditions: respect all `NOT_RUN` disclosures above, keep `ZWAAN_PLE_CONT=1` (`f2b3614`) off default `main`, and resolve the file-size watchlist / minor follow-ups before expanding those paths. **Do not start Z8, Z10, or publish a release without explicit user approval.**
