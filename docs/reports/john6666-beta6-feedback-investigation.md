# John6666 Independent `v0.1.0-beta.6` Feedback Investigation

## 1. Context, Scope & Community Attribution

This report investigates the independent `v0.1.0-beta.6` review published by **John6666** on Hugging Face Discourse:
<https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2>

John6666's review contributed the exact synthetic and English input recipes, the 64-token teacher-forced reference continuation, `/proc/self/io` `read_bytes` and `mincore` evidence, the 512-token context-capacity split/workspace anomaly, and CUDA startup observations. Per project policy, John6666 is credited here, in the regression harnesses, and in GitHub issues/PRs as an external independent reviewer and is **not** listed as a GitHub contributor or project member without explicit permission.

### Revisions & Environment Audited
- **Historical reference:** `v0.1.0-beta.6` (`4598e9df221b6eefc3609e34d43d8afc256b5e06`).
- **Current `origin/main`:** `39c17a521a002b5a176ebaf458e5b20850c17abe`.
- **Branch/PR #1 (SDK, reproducers, replay, telemetry, diagnostics, report):** `research/john6666-feedback` (`scratch/wt-zwaan-john6666-feedback`).
- **Branch/Draft PR #2 (atomic production fixes):** `fix/john6666-adaptive-telemetry-cuda` (`scratch/wt-zwaan-john6666-fixes`).
- **Active concurrent PR (untouched):** `PR #125` / `feat/rust-first-r3` (`c0eaa57`, `scratch/wt-zwaan-rust-first-r3`, `build-r3/`).
- **Local verification substrate:** CPU-only unmodified GGML `1579b02545274244eb159d204218d8dfab37baf0`. **Zero physical GPU or Colab sessions were started during Phase 1 or Phase 2.**

### Test Fixtures Preserved Verbatim
- **Model tested by John6666:** `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad`, `UD-Q4_K_M` (2 shards, 35,184,587,040 B; `qwen4exp`, 40 layers, 256 experts, 8 used/tok).
- **Synthetic 64 IDs:** `[100 + ((97 * i + 17) % 49900) for i in range(64)]`, `id_hash` = `713de0f31ef2` (first 12 hex of SHA-256 over default Python `json.dumps(list(ids))`).
- **English passage 64 IDs:** `tokenize(passage * 2, add_special=False)[:64]` (intentional trailing spaces at sentence ends), `id_hash` = `cf95cb410179` on Qwen4-35B-A3B.
- **Reference continuation & observed indices:** verbatim 64-token Off continuation and `observe = (0, 1, 4, 6, 7, 9, 13, 17, 30, 50, 52, 54, 63)` preserved in [john6666_replay_diag.py](../../tools/validation/john6666_replay_diag.py).

---

## 2. Master Finding Classification (Calibrated to Evidence Level)

Each finding uses only the agreed status labels: `CONFIRMED`, `REPRODUCED`, `ROOT CAUSE IDENTIFIED`, `FIX VERIFIED`, `NOT REPRODUCED`, `HARDWARE BLOCKED`, `INCONCLUSIVE`.

| ID | Finding | Status | Primary Source Locations (`origin/main`) | R3–R5 Conflict Risk |
| --- | --- | --- | --- | --- |
| **P1-1a** | 512-ctx split flip (`82` vs `121`) and ~3.2x TTFT jump (`1.44s` -> `4.41s`) via pinned-vs-pageable H2D cost model | `ROOT CAUSE IDENTIFIED` + `REPRODUCED` (cost-model C++/Rust FFI only; T4 live flip pending) | [native.py:446](../../zwaan/native.py), [zwaan_qwen2_create.cpp:684](../../engine/src/zwaan_qwen2_create.cpp), [zwaan_qwen2_eval.cpp:295](../../engine/src/zwaan_qwen2_eval.cpp), [adaptive_cost.rs:180](../../rust/crates/zwaan-engine-core/src/policy/adaptive_cost.rs), GGML `ggml-backend.cpp:1758-1777`, `ggml-cuda.cu:4705-4714` | None against `PR #125` (`feat/rust-first-r3`) |
| **P1-1b** | `compute_workspace_gpu: ~144 MiB -> 0` and stale `last_sched_splits = 121` during decode | `ROOT CAUSE IDENTIFIED` (fix prepared in Draft PR #2, CPU-tested; T4 verification pending) | [zwaan_qwen2_eval.cpp:314-317,418,508](../../engine/src/zwaan_qwen2_eval.cpp), [zwaan_qwen2_eval_split.cpp](../../engine/src/zwaan_qwen2_eval_split.cpp), [zwaan_qwen2_runner.cpp:199-236](../../engine/src/zwaan_qwen2_runner.cpp) | None against `PR #125` |
| **P1-1c** | Physical T4 first output ID `13` vs `220` + `62x` token `15` repetition at `n_ctx=512` (and Zwaan-vs-`llama.cpp` `oo=0/1` inversion) | `CONFIRMED` (in T4 logs) / `INCONCLUSIVE` & `HARDWARE BLOCKED` (causal root cause on T4 **not** proven by static/synthetic CPU analysis) / `NOT REPRODUCED` on synthetic CPU MoE | `docs/measurements/z10f-colab-sm75/closure-phase-d-competitive/phase_d_result.json`, [zwaan_qwen2_eval.cpp:418-508](../../engine/src/zwaan_qwen2_eval.cpp), [zwaan_qwen2_lifecycle_seq.cpp:23-57](../../engine/src/zwaan_qwen2_lifecycle_seq.cpp) | None |
| **P1-2** | Fixed-history English replay divergence (LFU vs Off; `A/B/C fresh == [13, 30, 50]` vs `A reuse 1..3`) | `CONFIRMED` (path & reset persistence mechanics documented; **residency persistence is not classified as a bug by itself**) / `INCONCLUSIVE` & `HARDWARE BLOCKED` (causal proof on T4 requires fixed-history replay + layer trace) | [zwaan_qwen2_lifecycle_seq.cpp:170-235](../../engine/src/zwaan_qwen2_lifecycle_seq.cpp), [zwaan_expert_cache_lfu.cpp:630-732](../../engine/src/zwaan_expert_cache_lfu.cpp) | Low (`R4b` touches only `ARGETRC` parser in `zwaan_expert_cache_lfu.cpp`) |
| **P2-1a** | Missing `/proc/self/io`, `mincore`, token hashes, PID, trial-order, per-trial EC occupancy, and split/workspace snapshots in benchmark harness | `ROOT CAUSE IDENTIFIED` + `FIX VERIFIED` (PR #1) | [z5_native_bench.cpp](../../tools/bench/z5_native_bench.cpp), [z5_bench_telemetry.h](../../tools/bench/z5_bench_telemetry.h), [john6666_telemetry.py](../../tools/bench/john6666_telemetry.py) | None |
| **P2-1b** | Identical output (`f91c3a3a5618`), `read_bytes=0` decode variance (Block 4 R1 `18.738` vs R2 `22.854 tok/s`) | `CONFIRMED` (telemetry gap) / `INCONCLUSIVE` & `HARDWARE BLOCKED` (needs T4 re-run with `ec_res_start` + clocks) | [zwaan_qwen2_lifecycle_seq.cpp:227-229](../../engine/src/zwaan_qwen2_lifecycle_seq.cpp), [z5_native_bench.cpp](../../tools/bench/z5_native_bench.cpp) | None |
| **P2-2a** | `NativeEngine.load_model` omitted `n_cpu_moe`; C header comment describes per-layer semantics while loader implements model-wide toggle | `ROOT CAUSE IDENTIFIED` + `FIX VERIFIED` (SDK in PR #1; `zwaan_engine.h:207` comment follow-up tracked) | [native.py:226-267](../../zwaan/native.py), [zwaan_native_abi_lifecycle.cpp:93,359-362,404](../../engine/src/zwaan_native_abi_lifecycle.cpp), [zwaan_engine.h:207](../../include/zwaan_engine.h) | None (zero C ABI change) |
| **P2-2b** | Missing `nvidia-cuda-runtime-cu12` / `nvidia-cublas-cu12` on Colab `--no-deps` install | `NOT REPRODUCED` (as a packaging bug) | [publish-pypi.yml:384-388](../../.github/workflows/publish-pypi.yml), [build_native_wheel.py:427-436](../../tools/packaging/build_native_wheel.py), [pyproject.toml](../../pyproject.toml) | None |
| **P2-2c** | Linux CUDA preload glob ordering picks `.13` before `.12` when both exist | `ROOT CAUSE IDENTIFIED` + `REPRODUCED` (fix prepared in Draft PR #2, unit-tested) | [_native_loader.py:312-324](../../zwaan/_native_loader.py) | Med (`R5` consolidates plugin discovery out of `_native_loader.py`) |
| **P2-2d** | SM75 cold startup (`92.5s` OLMoE TTFT with `0.25 MiB` reads; `15.46s` `hw_probe_ms`) | `ROOT CAUSE IDENTIFIED` (PTX-only `75-virtual`) / `HARDWARE BLOCKED` (live T4 `CUDA_CACHE_PATH` split timing) | [.github/workflows/publish-pypi.yml:31](../../.github/workflows/publish-pypi.yml), `cuda-substrate-cache.yml:37`, `release-windows.yml:39`, `windows-ci.yml:31` | None |

---

## 3. Detailed Technical Evidence & Proposed Fixes

### P1-1 — Context Capacity (`512` vs `2048`), Split Flip (`82` vs `121`), Workspace Drop, and `13` vs `220`

1. **Cost-model sensitivity (`ROOT CAUSE IDENTIFIED`, `REPRODUCED` in synthetic C++/Rust FFI):**
   - `Qwen4-35B-A3B` has `40` MoE layers (`3` separate CPU-mmap expert tensors per layer: `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`). Sparse indexer `qsa_active` is `0` at both `n_ctx=512` and `n_ctx=2048` (`arch.indexer.top_k == 2048`).
   - With `op_offload=false` (`oo=0`), CPU `MUL_MAT_ID` creates `40 * 2 + 2 = 82` splits. With `op_offload=true` (`oo=1`), `ggml-cuda.cu:4705-4714` offloads `GGML_OP_MUL_MAT_ID` for batch tokens `>= 32`, and `ggml-backend.cpp:1758-1777` forces `need_new_split = true` per offloaded tensor, yielding `1 + 40 * 3 = 121` splits.
   - [native.py:446](../../zwaan/native.py) sets `params.n_threads_batch = params.n_threads` (`4`). [zwaan_qwen2_eval.cpp:295](../../engine/src/zwaan_qwen2_eval.cpp) passes **pinned** `hw_prof_.pcie_h2d_bps` (~`11.17–11.9 GB/s` on T4; Phase D measured `pd_512_cold`: `hw_cpu_moe_gflops=282.396` at 8 threads, `hw_ddr_bw_gbs=38.8736`, `hw_pcie_h2d_gbs=11.1653`) into `zwaan_internal_estimate_op_offload()`, ignoring `pcie_pageable_h2d_bps` (~`5.5 GB/s` on pageable mmap).
   - **Draft PR #2 production fix (`fix/john6666-adaptive-telemetry-cuda`, Commit 1):** Does **not** force pageable unconditionally. Classifies each CPU-resident MoE routed expert tensor by its actual `ggml_backend_buffer_type_t` against `ggml_backend_dev_host_buffer_type(gpu_dev)`, computes exact pinned / pageable / harmonic-mixed / `pageable_fallback_pinned` bandwidth in canonical Rust (`resolve_op_offload_h2d_bandwidth`) and C++ mirror, and logs `hw_op_offload_h2d_source` + byte counts internally without changing C ABI v1.

2. **Scheduler workspace drop & stale split count (`ROOT CAUSE IDENTIFIED`):**
   - Block 3 prefill (`n_tokens=64`, `oo=1`) writes `last_sched_splits = 121` at [zwaan_qwen2_eval.cpp:508](../../engine/src/zwaan_qwen2_eval.cpp). On decode step 1 (`n_tokens=1`), `recreate_sched(false)` creates an unreserved scheduler (`compute_workspace_gpu = 0`), then `try_eval_split_decode()` returns before line `508`, leaving `121` stale for all 63 decode steps. Zero workspace does not mean GPU execution stopped.
   - **Draft PR #2 production fix (Commit 2):** Adds internal `prefill_sched_splits`, `decode_sched_splits`, `prefill_workspace_gpu`, `decode_workspace_gpu`, and `last_eval_used_split_exec` fields to `RunnerStats` (public C ABI v1 `zwaan_exec_stats_t` unchanged), resets `last_sched_splits = 0` on `recreate_sched()`, and updates decode/prefill split counts and split-executor `io_vram_bytes()` on split-path returns.

3. **Physical T4 `13` vs `220` (`62x` token `15`) & Zwaan-vs-`llama.cpp` inversion (`CONFIRMED` / `INCONCLUSIVE` / `HARDWARE BLOCKED`):**
   - Repo T4 logs (`phase_d_result.json`, `sec_6a_qwen4_llama[0]`, unmodified `llama.cpp 1579b02`, `ctx=512, pp=64`, identical synthetic prompt) show the same two continuations flipping across `op_offload`:
     - `llama.cpp op_offload_0`: `[220, 16, 15, 15, 15, ...]` (`ttft=9280.1 ms`, `dec=13.064 tok/s`).
     - `llama.cpp op_offload_1`: `[13, 198, 256, 220, 16, ...]` (`ttft=88002.9 ms`, `dec=14.261 tok/s`).
   - John6666 observed the **opposite** mapping on Zwaan (`82` splits -> `13`, `121` splits -> `220, 16, 15 x 62`). Static analysis and synthetic CPU MoE tests (`test_zwaan_john6666_regressions.cpp`, Suite B: `qwen3moe`, `n_ctx=512` vs `2048`, both creation orders, 3 resets, `ForceOff` vs `ForceOn`, `max_abs_diff == 0.0f`) rule out creation-order, reset, and readback bugs on **CPU**, but do **not** prove the causal root cause of the physical T4 divergence. Resolving whether the T4 flip is pure CPU-vs-CUDA accumulation order or hides a prefill placement/readback issue requires the T4 layer trace in [john6666-t4-validation-plan.md](../plans/john6666-t4-validation-plan.md).
   - Block 3's `26.99 tok/s` on `62` repetitions of token `15` is excluded from performance comparisons (`degenerate_repetition = true`).

### P1-2 — Fixed-History Numerical Parity & Reset Survival
- [zwaan_qwen2_lifecycle_seq.cpp:170-235](../../engine/src/zwaan_qwen2_lifecycle_seq.cpp) clears KV, recurrent state, and samplers, increments `logits_generation_`, calls `expert_cache_->flush_promotions()`, and checks VRAM headroom. It intentionally keeps resident GPU expert slots warm across `reset()`.
- **Important nuance:** Retaining GPU expert cache residency across `reset()` is **not** classified as a bug by itself. It is an expected warm-cache design whose correctness impact (switching subsets of routed experts between CUDA and CPU branches across `A reuse 1..3`) must be quantified on T4 via fixed-history teacher-forced replay ([john6666_replay_diag.py](../../tools/validation/john6666_replay_diag.py)). Because cache OFF (`hybrid_split_active=0`) and LFU (`hybrid_split_active=1`) use different execution paths, OFF-vs-LFU does not isolate cache residency alone.

### P2-1 — Performance Variability & Telemetry Gaps
- Closed in PR #1 (`z5_native_bench.cpp`, `z5_bench_telemetry.h`, `john6666_telemetry.py`): `pid`, `trial_order`, `input_token_hash`/`output_token_hash`, `/proc/self/io` `read_bytes` deltas (`null` distinct from `0`), read-only `PROT_NONE` `mincore(2)` host residency, `prefill_sched_splits`/`decode_sched_splits`, `compute_workspace_gpu_after_{prefill,decode}_mib`, `ec_res_start`, per-trial EC deltas, `--emit-per-token-latency`, repetition guard, clocks (`null` when unavailable), and `classify_zero_read_variance()`.
- Block 4 R1 (`18.738 tok/s`) vs R2 (`22.854 tok/s`), `read_bytes=0`, hash `f91c3a3a5618` remains `INCONCLUSIVE` / `HARDWARE BLOCKED` pending T4 re-measurement.

### P2-2 — SDK `n_cpu_moe`, Packaging, Discovery & SM75 Native Cubin Analysis
- **`n_cpu_moe` SDK exposure (PR #1):** Exposed `n_cpu_moe: int = -1` in `NativeEngine.load_model()` with `< -1` validation and model-wide host-expert documentation matching `zwaan_native_abi_lifecycle.cpp:93,359-362,404`. Zero C ABI change.
- **Standard `[cuda]` vs `--no-deps`:** `publish-pypi.yml:384-388` and `build_native_wheel.py:427-436` declare `nvidia-cuda-runtime-cu12>=12.0,<13.0` and `nvidia-cublas-cu12>=12.0,<13.0` in `Requires-Dist` for both `v0.1.0-beta.6` and `origin/main`. Missing cu12 `.so` libs occurred strictly under `--no-deps`.
- **Linux CUDA 12 SONAME discovery (Draft PR #2, Commit 3):** `_native_loader.py` now parses `libggml-cuda.so`'s ELF `.dynstr` for `libcudart.so.<N>\0` (default `12`), prioritizes `nvidia.*` wheels -> `CUDA_HOME`/`CUDA_PATH` -> `/usr/local/cuda-{major}*/lib64` -> `/usr/local/cuda/lib64` -> `/opt/cuda/lib64`, and strictly matches `.{major}` / `.{major}.*` so `.13` is never loaded for a CUDA 12 plugin.

#### SM75 Native Cubin (`75-real`) Package Size & Build Cost Analysis
Measured live from PyPI JSON metadata, GitHub Release assets, and `publish-pypi.yml` CI runs:

| Artifact / Metric | Measured Value | Budget / Limit | Notes |
| --- | --- | --- | --- |
| `zwaan_inference_cuda-0.1.0b6-py3-none-manylinux_2_28_x86_64.whl` | `102,674,521 B` (`97.92 MiB`) | `--max-mib 99` (`publish-pypi.yml:387`), PyPI hard limit `100 MiB` | Only `1.08 MiB` CI headroom (`2.08 MiB` to PyPI limit) |
| `zwaan_inference_cuda-0.1.1a1-py3-none-manylinux_2_28_x86_64.whl` | `102,674,518 B` (`97.92 MiB`) | `99 MiB` / `100 MiB` | Same `75-virtual;80-virtual;86-real;89-real` matrix |
| `zwaan-inference-0.1.1-alpha.1-windows-x86_64-cuda.zip` | `111,347,997 B` (`106.19 MiB`) | GitHub Release asset cap (`2 GiB`) | Includes Windows binaries + CUDA plugin |
| Cold `publish-pypi.yml` run (`v0.1.0-beta.4` / `v0.1.0-beta.3`) | `54 min` / `64 min` | `timeout-minutes: 150` | 4-core `ubuntu-latest` compiling 2 `-real` + 2 `-virtual` targets |
| Cached `publish-pypi.yml` run (`beta.5` / `beta.6` / `v0.1.1-alpha.1`) | `11–13 min` | `timeout-minutes: 150` | Exact-key CUDA substrate cache hit |

- **Tradeoff:** With `GGML_CUDA_COMPRESSION_MODE=size`, two `-real` architectures (`86-real;89-real`) already saturate `97.92 MiB` (~`40–45 MiB` compressed per native SASS arch). Adding `75-real` to the single PyPI wheel would immediately breach the `99 MiB` CI cap and `100 MiB` PyPI limit, and add an estimated ~`30–40%` (`+15–25 min`) cold PTXAS compile time on cache misses (0 min on cache hits).
- **Recommendation:** Keep `75-virtual;80-virtual;86-real;89-real` in the default PyPI wheel so Ampere/Ada users stay under `100 MiB`, and ship dedicated `75-real` (Turing) wheels via the PEP 503 multi-arch `--find-links` index (Issue `#41`). Use [cuda_startup_diag.py](../../tools/validation/cuda_startup_diag.py) (`--isolate-jit-cache`) on T4 to quantify actual cold-vs-warm SM75 PTX JIT duration before deciding on split wheels.

---

## 4. Rust-First `R3`–`R5` Conflict Matrix & Merge Sequence

Checked directly against `PR #125` (`feat/rust-first-r3` @ `c0eaa57`):

| Branch / PR | Overlapping Files with `PR #125` | Overlap with Each Other | Merge Order |
| --- | --- | --- | --- |
| `PR #125` (`feat/rust-first-r3`) | — | — | **1.** Merge first |
| PR #1 (`research/john6666-feedback`) | `engine/CMakeLists.txt` (disjoint tail test block under `if(ZWAAN_BUILD_TESTS)` only) | Zero overlap with Draft PR #2 | **2.** Rebase/merge after `PR #125` |
| Draft PR #2 (`fix/john6666-adaptive-telemetry-cuda`) | **Zero** overlapping files | **Zero** overlapping files with PR #1 | **3.** Ready for review after PR #1 (or independently) |
| Combined T4 Validation ([john6666-t4-validation-plan.md](../plans/john6666-t4-validation-plan.md)) | — | — | **4.** Pre-Alpha.2 gate after Rust-first finishes |

*Note:* `PR #125` modifies `engine/src/zwaan_internal_policy.cpp` and `zwaan_internal_policy_abi.h`; Draft PR #2 intentionally avoids both files. `R5` will later consolidate plugin discovery out of `zwaan/_native_loader.py`; Commit 3 of Draft PR #2 is self-contained and easy to port into Rust discovery when `R5` lands.

---

## 5. GitHub Project #2 Tracking (Duplicate-Free)

- **Existing issues to comment/update (no duplicates):** `#29` (P1-1a pageable/pinned H2D), `#34` (P2-2d SM75 PTX JIT), `#38` (P2-1 telemetry upgrades), `#41` (P2-2b `[cuda]` vs `--no-deps` + SM75 `75-real` wheel-size analysis).
- **4 new non-duplicate issues opened in Phase 2:**
  1. Separate prefill/decode scheduler telemetry and clear stale split counts after `recreate_sched`.
  2. T4 physical investigation of Qwen4-35B-A3B `n_ctx=512` `oo=0/1` inversion (`13` vs `220`) and fixed-history LFU/OFF replay.
  3. Expose `n_cpu_moe` in `NativeEngine.load_model` and align `zwaan_engine.h:207` model-wide comment.
  4. Enforce CUDA major SONAME (`.12`) and versioned toolkit dir discovery on Linux.

---

## 6. Alpha.2 Release Blockers vs Performance & Ergonomics Backlog

### Real Alpha.2 Release Blockers
1. **Physical T4 numerical check (P1-1c / P1-2):** Resolve the `13` vs `220` (`62x` token `15`) Zwaan-vs-`llama.cpp` `oo=0/1` inversion and capture fixed-history English LFU/OFF mutual logits on T4 per [john6666-t4-validation-plan.md](../plans/john6666-t4-validation-plan.md).
2. **Transfer-source-aware H2D bandwidth fix (P1-1a, Draft PR #2 Commit 1):** Verify on T4 that `UD-Q4_K_M` mmap experts select `pageable` H2D and stay stably on `cost_model_keep_cpu` at `n_ctx=512/2048` with `n_threads=4`.

### Performance & Ergonomics Backlog (Non-Blocking for Alpha.2)
- P1-1b: Prefill/decode split telemetry separation (Draft PR #2 Commit 2).
- P2-1: Optional automated Block 4 zero-read variance report wrapper (PR #1).
- P2-2a: `n_cpu_moe` SDK exposure (PR #1) + `zwaan_engine.h:207` comment update + optional `n_threads_batch` parameter in `create_context()`.
- P2-2c: Linux CUDA 12 SONAME discovery (Draft PR #2 Commit 3; consolidate in `R5`).
- P2-2d: Dedicated `75-real` wheel on PEP 503 multi-arch index (`#41`) if T4 JIT diagnostics justify it.

---

## 7. Remaining Uncertainties & Unverified Items
- `[TEST EDİLMEDİ]` All physical GPU / Tesla T4 runs (deferred until Rust-first completes and maintainer approves Colab execution).
- Causal explanation of the Zwaan-vs-`llama.cpp` `oo=0/1` inversion (`13` vs `220`) on `Qwen4-35B-A3B` at `n_ctx=512` (`INCONCLUSIVE` / `HARDWARE BLOCKED`).
- Whether GPU expert cache residency differences across `reset()` explain part or all of the Block 4 R1 vs R2 speed variance (`18.738` vs `22.854 tok/s`, `read_bytes=0`) or whether host/GPU clock jitter dominates (`INCONCLUSIVE` / `HARDWARE BLOCKED`).
