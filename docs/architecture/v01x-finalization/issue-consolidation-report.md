# GitHub Issue Consolidation & Project #2 Report (Part C)

- **Audit date:** `2026-12-30`
- **Repository:** `zwaan-labs/zwaan-inference` @ `bbc7204`
- **Policy applied:** `~/agent-memory/global/issue-closure-policy.md` (close implementation-complete issues as `completed` with the 4-line evidence template when only additional physical hardware validation remains; record unverified hardware in [`../../hardware/compatibility.md`](../../hardware/compatibility.md) as `NOT TESTED`; never close known unresolved correctness, security, memory-safety, or functional defects).
- **Result summary:** **`39 -> 15` open issues** (`24` closed: `16` `VERIFIED RESOLVED`, `2` `OBSOLETE`, `0` `DUPLICATE`, `2` `HARDWARE VALIDATION ONLY`, `4` `FUTURE RESEARCH`; **`15` kept OPEN**). Project #2 (`Zwaan Development`) synchronized (`Status = Done` on all `24` closed issues + stale R2 DraftIssue `PVTI_lADOFhLmYs4BwSTbzhWdZQM`).

**Live post-apply verification (`2026-12-30T15:33:33Z` UTC):** `open_issues=15` (`[18, 29, 30, 34, 37, 39, 41, 43, 44, 45, 68, 126, 127, 128, 129]`), `Project #2 total=126` (`closed_not_done=[]`, `open_marked_done=[]`, `non_done_drafts=[]`), rendered HTML comment spot-checks passed on `#26, #28, #35, #42, #49, #59, #96` (UTF-8, real newlines, zero literal escapes or mojibake), `PR #131` file overlap `= {}`.

---

## 1. Closed as `VERIFIED RESOLVED` (`completed`, 16 Issues)

| # | Title (Short) | Merged Evidence (`origin/main`) | Remaining Unverified HW (Tracked in `compatibility.md`) |
| ---: | --- | --- | --- |
| `#26` | Native MoE & hybrid graphs | PR `#113` (`4ddafffc`), Z10-F SM75 `34`-ckpt (`33/34 OK`), R4 | `phi3`/`phimoe`/`mistral3`/`openai-moe`/`MXFP4` real GGUFs, RTX 3050 Ti Gemma-4-26B re-run |
| `#27` | Hybrid/recurrent state compat & reuse boundaries | `17301f1`, `44bf69d`, `796cd8f`, `ca3abb8`, PR `#113` | Clean `plamo2` ckpt, `Qwen3-Next`/`kimi-linear` real GGUFs |
| `#28` | Native P3 MoE streaming & S1/K1 KV tiers | PR `#58` (`3dd4525`, `v0.1.0-beta.1`), Z10-F SM75 `Qwen4-35B` `8192/512` `25.50 tok/s` `32/32` | `>=48 GB` RAM `Qwen4-35B` `pp=2080 > 2048` needle retrieval |
| `#32` | `[Research]` Packed KV/state representations | `docs/research/z10f-kv-packing-eval.md` (`eab2490` `24/0`, `9b03439` `SmolLM2` `5/0`, `e0eda0a` `Q5_0`) | GPU H2D/D2H transfer economics (thermal pause) |
| `#33` | Execution-verified CPU ISA dispatch & affinity | `zwaan_cpu_isa.cpp`, `zwaan_cpu_threadpool.h` (`Z10B-04`), `pr33386` removed (`f43162f`) | Win `>64` LP `SetThreadGroupAffinity`, local PGO/LTO A/B |
| `#38` | Matched-engine `nootxlm` harness | `tools/bench/nootxlm_sequence_harness.py` + PR `#130` telemetry (`3045e9f`) | Local RTX 3050 Ti 6-session & `@nootxlm` second-reader run |
| `#51` | MLA compressed latent KV & decoupled RoPE | `6f3971b`, `d14b1f0`, `e0eda0a` (`deepseek32/4/41`, `glm-dsa/5-next`, `kimi-*`, `mistral-large4`) | Released real GGUFs vs `1579b02` |
| `#52` | Hetero per-layer KV in `PagedKvCache` & `prune_shared` | PR `#113` (`prune_shared`), `e0eda0a`, `06ec6c2`, `zwaan_qwen2_runner.cpp:304` verified | Multi-arch hetero real GGUFs (e.g. DeepSeek 4.1) |
| `#53` | Specialized attn/act/RoPE primitives | `6f3971b`, `d14b1f0` (`zwaan_sparse_indexer`, `zwaan_rel_pos_ops`, SiTU/QK-clip) | Real `MXFP4` GGUFs vs `1579b02` |
| `#54` | Multi-family tokenizer & chat-template parity | PR `#113` (`52/52`) + R3a PR `#125` (`81e2b0e`, `323/0` across 9 real models) | Real GGUFs for synth-only tokenizers (`llama-bpe`/`tekken`/`t5`) |
| `#55` | Looped / hyper-connection graph primitives | `6f3971b` (`zwaan_hc_ops`), `d14b1f0`, `107aad8`, `3d60d24` (`qwen4exp blk.40` MTP) | Unreleased/missing GGUFs (`inkling2*`, `deepseek4/4.1`, `glm5-next`) |
| `#60` | Compatibility Expansion Wave policy & weekly workflow | PR `#113` policy, `AGENTS.md:77`, `.github/workflows/compatibility-discovery.yml` | None (CI/governance; online Basalt poll optional) |
| `#61` | Automated matrix & oracle validation harness | `tools/validation/z8_model_matrix_harness.py`, `z8_eval_metrics.cpp`, `test_compatibility_registry.py` | Optional `>=48 GB` RAM `Qwen4 pp=2080` cell |
| `#69` | Windows Z4.4 audit follow-ups | `desktop_session`, CUDA 13.x `*_13.dll` diagnostics, `release-windows.yml:142` `test_win32_platform.exe` | Physical Win11 hybrid `EfficiencyClass`, MSVC `expf` L6 trace |
| `#72` | FerrousLLM competitive architecture study | `docs/research/z5-competitive-architecture-study.md` (`215de0e`) | Windows-only Win32 `src/tiered.rs` runtime benchmark |
| `#96` | Dense/Hybrid `partial_gpu -> full_gpu` cliff planner | PR `#110` (`08afb971`), PR `#113`, `native_plan.rs:381-678`, `bench_report/native.rs` | `@Alias4D` physical Windows `v0.1.0-beta.5+` confirmation |

## 2. Closed as `OBSOLETE` (2 Issues)

| # | Reason | Evidence |
| ---: | --- | --- |
| `#49` | `not planned` | `.github/workflows/cuda-sharded-build.yml` retired in PR `#124` (`c8a9bec`); Layer 1 CUDA substrate cache (`#48`) already provides `~15.4×` warm speedup. |
| `#59` | `completed` | Recurring Compatibility Expansion Wave program is operationalized in `docs/architecture/compatibility-expansion-policy.md`, `.github/workflows/compatibility-discovery.yml`, `compatibility-registry.json`, and `docs/roadmap/`; standing umbrella issue is obsolete. |

## 3. Closed as `HARDWARE VALIDATION ONLY` (`not planned`, 2 Issues)

| # | Evidence & Destination |
| ---: | --- |
| `#42` | Native Z1–Z3 validation on L4/A100/Blackwell, ROCm/HIP, ARM64, Metal & Windows non-Qwen2 — moved to [`docs/hardware/compatibility.md`](../../hardware/compatibility.md) with explicit **`NOT TESTED`** status. |
| `#71` | Physical Apple Silicon & Intel Mac Metal runtime validation — moved to [`docs/hardware/compatibility.md`](../../hardware/compatibility.md) with explicit **`NOT TESTED`** status (paravirtual hosted Metal `has_simdgroup_mm == false` fail-closed noted; corrected from earlier `GGML_PREC_F32` note). |

## 4. Closed as `FUTURE RESEARCH` (`not planned`, 4 Issues)

| # | Destination |
| ---: | --- |
| `#31` | `v0.2.x` roadmap ([v01x-optimization-roadmap.md §4](v01x-optimization-roadmap.md)) — persistent KV/hybrid serialization (`[ABI-APPROVAL-NEEDED #3]`). |
| `#35` | `v0.2.x` / upstream GGML — `fattn-mma-f16` `VKQ_C` FP16 accumulator repro preserved in `docs/research/ggml-fattn-fp16acc/`. |
| `#36` | `v0.2.x` / upstream GGML — MMQ `src1_q8_1_padding` `initcheck` repro preserved in `docs/research/ggml-mmq-initcheck/`. |
| `#50` | `v0.2.x` / CI infra — draft `docker/Dockerfile.manylinux-cuda128` preserved on `origin/main` pending GHCR publish approval. |

## 5. Kept `OPEN` — `ACTIVE DEFECT` / Unresolved Functional Work (15 Issues)

| # | Category | Why Kept Open |
| ---: | --- | --- |
| `#18` | Security / CI | `pr-policy-gate` shared `app_id: 15368` check-name spoofing risk before making it a required check (Risk 1+2 fixed; Risk 3 open). |
| `#29` | Active Defect / Perf | Transfer-source-aware pinned vs pageable H2D bandwidth fix in Draft PR `#131` (pending T4 verification). |
| `#30` | Unresolved Feature / ABI | `RFC-Z9-ABI-01` (`async_transfer`), `isolation_domain` HTTP wiring (`Z10B-27`), true indirect block-table paged FA. |
| `#34` | Active Perf / Defect | Multi-shape `error-910` check + SM75 PTX JIT cold-startup split timing (`cuda_startup_diag.py`). |
| `#37` | Quality / Correctness | `Q4_0` KV `PPL 774.173` collapse on `qwen2.5-q4_k_m` SM86 `FA=1` + `bitnet` SM75 retest / `Z10B-35`. |
| `#39` | Incomplete Mandatory AC | `tools/bench/state_reuse_and_benny_suite.py` lacks hybrid/recurrent long-context state-reuse arms (zero `hybrid`/`recurrent` hits on `origin/main`). |
| `#41` | Packaging / Distribution | PEP 503 `--find-links` multi-arch (`75-real` Turing) wheel publishing & `GGML_CPU_ALL_VARIANTS=ON` evaluation. |
| `#43` | Legacy Retirement (`G5`) | `L1–L2` merged in PR `#136` (`3c184b1`, `-21,456` LOC, 45 files removed, Vulkan/ROCm on `ggml_substrate`, unmodified `llama.cpp 1579b02` oracle); **`L3–L4` (`--engine subprocess` and `ARGUS_*` env/CLI fallbacks) remain open**. |
| `#44` | Unresolved Speculative / Research | `save_recurrent_snapshot` `xfer_us` (`2120–2714 ms` MTP), `AUTO` fallback horizon, `editing k=1`/`nl k=4` divergences, structured outputs / distributed scope. |
| `#45` | Operational Readiness | Long-duration serving soak, `Z10B-27` HTTP `isolation_domain`, daemon/auth hardening (`Z10B-13`). |
| `#68` | Config Defect | `DEFAULT_KV_CACHE_TYPE = "q4_0"` still active in `rust/crates/zwaan-core/src/config/mod.rs:56` (`L4` schema-v4 cutoff pending). |
| `#126` | Active Bug | Prefill/decode scheduler telemetry separation & stale `last_sched_splits` (Draft PR `#131` Commit 2). |
| `#127` | Active Parity Bug | Physical T4 `Qwen4-35B-A3B` `n_ctx=512` `oo=0/1` inversion (`13` vs `220`) & fixed-history replay root cause still `INCONCLUSIVE`. |
| `#128` | Active Docs / SDK Bug | `include/zwaan_engine.h:204` comment still states per-layer `n_cpu_moe` while native loader is model-wide (SDK landed in PR `#130`). |
| `#129` | Active Bug | Linux CUDA `.12` major SONAME preload & versioned toolkit discovery in `zwaan/_native_loader.py` (Draft PR `#131` Commit 3). |

---

## 6. Post-Audit Open-Issue Reconciliation (`2026-12-31`)

- **Closed in PR `#131` (`7f81b36ba4337a551b125800c62fca82f8624049`):** **`#29`**, **`#126`**, and **`#129`** (`completed`, Project `#2` `Status = Done`), bringing open issues from `16` down to `13`.
- **Closed in PR `#139` (`02af893`):** **`#128`** (model-wide `n_cpu_moe` comment/docstring aligned) and **`#39`** (hybrid/recurrent state-reuse arms & compatibility matrix added; physical GPU sweep tracked `NOT TESTED` in `docs/hardware/compatibility.md`), bringing open issues from `13` down to `11`.
- **Optimization merge PR `#140` (`dd99fa5`, `7972a16`):** `O3` canonical Rust DDR curve bridge and `O5` split-decode zero-alloc / `paged_delta` mask fast path (`23/23` CI green; GPU A/B `NOT TESTED`).
- **Closed in PR `#141` (`9871c9e`, `14d9eff`, `d9e842c`):** **`#134`** (`completed`, Project `#2` `Status = Done`) — all 6 original CPU failures resolved with zero tolerance relaxation (`test_zwaan_spec_mtp:431,433,520` invalid test assumptions vs canonical full-prompt hidden capture; `test_zwaan_spec_ngram:792` & `test_zwaan_z43_moe_qsa:569,628` `Z77-FAOFF-01` `1–2 ULP` drift while `FlashAttn` is `0x0p+0` bit-exact; zero shared mechanism with `#127`). **`#127`** remains **`OPEN` (`Testing`)** with `Qwen2Runner::reset()` `hidden_capture_bufs_` cleared and `test_zwaan_reset_determinism` (`86/0` Release + ASan/UBSan + `23/23` CI) pending physical T4 exit gates (`order_fresh_512_ec_off`, `n1_cand_replay_eng`).
- **PR C updates (Phase 2–4):** **`#34`** gains default `1 GiB` `CUDA_CACHE_MAXSIZE` + `cuda_jit_cache_status()` + `cuda_startup_diag.py` `phase_attribution` / `plugin_so` fix (no native SM75 SASS claimed; `#34` and `#41` remain `OPEN`). **`O9`** adds `n_threads_batch` and explicit `0` auto passthrough in `zwaan/native.py`. **`#68`** runtime/CLI gaps are already resolved on `main`; retiring `DEFAULT_KV_CACHE_TYPE = "q4_0"` stays deferred to schema-v4 (`L4`). **`#43`** has `L1–L2` merged (`3c184b1`) with `L3–L4` remaining open. Consolidated validation plan extended with **`capitaharlock`'s** `2K/8K/16K/(32K)` + `64` gen T4 long-context matrix (`PREPARED / NOT LAUNCHED`).
- **Final live open-issue count: `10` open issues** (`closed_not_done=[]`, `open_marked_done=[]`):
  `#18, #30, #34, #37, #41, #43, #44, #45, #68, #127`.
