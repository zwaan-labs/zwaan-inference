# Consolidated `v0.1.x` Physical GPU Validation Plan

> **STATUS: `PREPARED / NOT LAUNCHED` — AWAITING MAINTAINER APPROVAL**
> No Colab or physical GPU session has been started for this plan. All items below remain **`[NOT TESTED]`** until executed under maintainer approval with thermal watchdogs enabled.

## 1. Preserved Comparison Points (4-Way Matched Protocol)

All performance and parity measurements reuse the existing unmodified GGML `1579b02545274244eb159d204218d8dfab37baf0` substrate and existing repo harnesses (`tools/bench/nootxlm_sequence_harness.py`, `tools/bench/state_reuse_and_benny_suite.py`, `tools/bench/z5_native_bench.cpp`, `tools/bench/john6666_telemetry.py`, `tools/validation/john6666_replay_diag.py`, `tools/validation/cuda_startup_diag.py`, `tools/validation/z9_external_hw_kit.py`, `tools/diff_diag/llama_oracle_diff_diag.cpp`):

| Point | Label | Git SHA / Ref | Purpose |
| --- | --- | --- | --- |
| **Point 1** | Pre-Rust-first baseline | `47b6b09d337108d98f1809a2376b7f69c3948a51` | Engine baseline before PR `#119` (`R0–R1`); identical engine tree to `v0.1.1-alpha.1` (`852d269`). |
| **Point 2** | Post-Rust-first, pre-legacy-retirement | `bbc7204` | Post-`R5b` (PR `#132`), immediately prior to `L1–L2` retirement (PR `#136`). |
| **Point 3** | Final optimized Zwaan | Final `main` SHA after PR C | Includes `L1–L2` (`3c184b1`), `O2–O7` (`8026192`), PR `#131` (`7f81b36`), PR `#139` (`02af893`, `#128`/`#39`), PR `#140` (`7972a16`, `O3`/`O5`), PR `#141` (`d9e842c`, `#134`/`#127`), and PR C (`#34` `1 GiB` JIT cache default, `O9` SDK `n_threads_batch`). |
| **Point 4** | Independent `llama.cpp` oracle | `1579b02545274244eb159d204218d8dfab37baf0` | Unmodified upstream reference (zero patches) for numerical and throughput parity. |

## 2. Eight Required Validation Scopes

### Scope 1 — `#127` Reset-Isolation & English Fixed-History Replay (`Qwen4-35B-A3B`)
- Run `order_fresh_512_ec_off`: `ZWAAN_EXPERT_CACHE_MODE=off`, `n_ctx=512`, `A_fresh -> reset() -> A_reuse_1 -> A_reuse_2`, plus fresh `B_fresh`.
  - **Exit gate:** `A_fresh == A_reuse_1 == A_reuse_2 == B_fresh` **bit-exact** (confirms step-9 drift in `lfu` mode was strictly warm `ExpertCache` residency transitioning `CPU -> CUDA0` `MUL_MAT_ID`, not a hidden `reset()` leak).
- Run `n1_cand_replay_eng`: teacher-forced `english-ref` prompt (`n_ctx=512`) comparing `ec=lfu` vs `ec=off` against Point 4 (`llama.cpp 1579b02`) token logprobs/KL/cosine.
  - **Exit gate:** Zero degenerate repetition (`max_run_length < 16`), finite logits, document exact `mad` / `cos` / top-1 flips; `#127` closes **only** if both exit gates pass with no defect found.

### Scope 2 — Mixed-Eval Scheduler Telemetry
- Exercise `eval_mixed_embeddings()` (or `Mixed` MoE prefill + decode) on GPU and record `prefill_sched_splits`, `decode_sched_splits`, `last_sched_splits`, `prefill_workspace_gpu`, `decode_workspace_gpu`, and `last_eval_used_split_exec`.
- **Exit gate:** Prefill and decode split counts remain strictly separated without stale carryover across transitions.

### Scope 3 — Clean-Wheel `NativeEngine` Loading & `#34` SM75 JIT Diagnostics
- Create an isolated `/tmp/zwaan-clean-wheel-venv` with **no repo checkout on `sys.path`** (zero source shadowing). Install built `zwaan-inference` + `zwaan-inference-cuda` wheels.
- Verify `NativeEngine()` loads `libzwaan_native_engine.so` + `zwaan_cuda/_lib/libggml-cuda.so` cleanly (`47 + 57` C99 ABI, `0` `libllama`, `0` `libargus`), run `cuda_startup_diag.py --isolate-jit-cache`, and verify `jit_cache.cache_maxsize_bytes == 1073741824` (`1 GiB`) default, `plugin_so != null`, `cuobjdump` arch classification (`75-virtual` PTX, **no native SM75 SASS claimed**), and `phase_attribution` separation across two distinct models (no cross-model cache eviction).

### Scope 4 — `O2–O7` Correctness & Isolated A/B Performance (`Exp 2–Exp 6`)
- Execute controlled A/B runs from `docs/architecture/v01x-finalization/argus-legacy-performance-audit.md`:
  - **Exp 2 (`O2`):** Context-cached policy snapshot overhead (`µs/tok`).
  - **Exp 3 (`O3`):** Cold `context_create_ms` with vs without pre-populated canonical Rust DDR curve (`force_ddr_reprobe=true` vs cache hit).
  - **Exp 4 (`O5`):** Split-decode `paged_kv=true` (`8K` / `32K`) `partition_us + cpu_overhead_us/tok`, `p99` ITL, bit-exact logits (`mad == 0.0f` vs non-delta control).
  - **Exp 5 (`O4`):** Python `generate_tokens_stream` (`max_tokens=64, 256, 1024`) host overhead.
  - **Exp 6 (`O6–O7` + PR `#131`):** `Qwen4-35B` `n_ctx=512/2048` `oo=auto` stability (`cost_model_keep_cpu`), zero-copy alias & pre-bound `gallocr` skip `memcheck` cleanliness.

### Scope 5 — Legacy Retirement (`L1–L2`) Performance Impact (`Exp 1`)
- Run identical native build configs on **Point 2 (`bbc7204`)** vs **Point 3 (final `main`)** with `ZWAAN_BUILD_REFERENCE=OFF` (or isolated `L2` diff) to verify `|Δ| <= 1.0%` outside run noise, confirming zero hidden runtime linkage.

### Scope 6 — Remaining GPU-Dependent C++ Regression Tests
Compile with `-DZWAAN_BUILD_TESTS=ON -DGGML_CUDA=ON` and execute on physical GPU (plus `compute-sanitizer --tool memcheck` where feasible):
- `test_zwaan_reset_determinism --gpu`
- `test_zwaan_z4_hybrid --gpu`
- `test_zwaan_z43_moe_qsa --gpu`
- `test_zwaan_moe_split_exec --gpu`
- `test_zwaan_hybrid_split_batch --gpu`
- `test_zwaan_expert_cache --gpu`
- `test_zwaan_o3_o5_perf` (CPU + CUDA context create check)

### Scope 7 — Matched Benchmark Protocol (`Points 1–4`)
- Run `tools/bench/nootxlm_sequence_harness.py` (fixed prompts, alternating order, GPU clocks/temp/power/VRAM logged) across **Points 1, 2, 3, and 4**.
- Run `tools/bench/state_reuse_and_benny_suite.py` covering dense Qwen2 and hybrid/recurrent arms (`2K, 8K, 16K, 32K, 64K` where VRAM/RAM safely permits without silent truncation or precision lowering).

### Scope 8 — Community-Requested Long-Context Expert-Cache Pressure Matrix (`capitaharlock`, Hugging Face)

> External suggestion (independent community reviewer **`capitaharlock`**, Hugging Face):
> *"Have you tried the same T4 comparison with a longer prompt, say 16k tokens already in the context before you time the next 64? I’m curious how much room that leaves for the expert cache and whether the gap with llama.cpp changes."*
>
> **Note:** Suggestion recorded here only. Zero external replies have been posted and zero performance claims are made ahead of measurement.

#### Workload & Context Capacity Contract (`Qwen4-35B-A3B UD-Q4_K_M`, Tesla T4 `SM75`)
Configured context capacity (`n_ctx`) is **not** populated prompt length (`n_pp`). Always allocate `n_ctx >= n_pp + 64` (recommended `+512` headroom) so zero silent truncation occurs:

| Cell | Populated Prompt (`n_pp`) | Min Configured Capacity (`n_ctx`) | Generated (`n_gen`) | Priority |
| --- | ---: | ---: | ---: | --- |
| `LC-2K` | `2,048` | `>= 2,560` | `64` | Required baseline anchor |
| `LC-8K` | `8,192` | `>= 8,704` | `64` | Required mid-context point |
| `LC-16K` | **`16,384`** | **`>= 16,896`** | **`64`** | **Mandatory community target** |
| `LC-32K` | `32,768` | `>= 33,280` | `64` | Optional (subject to measured VRAM/RAM feasibility) |

- **Matched inputs:** identical GGUF shards, quantization (`UD-Q4_K_M`), deterministic prompt token IDs (record SHA-256), sampling config (`temp=0, top_p=1, top_k=off, seed=0`), alternating trial order, repeated trials (`n >= 3` per cell where budget permits) reusing `nootxlm_sequence_harness.py` / `z5_native_bench` / `john6666_telemetry.py` and unmodified `llama.cpp 1579b02`.
- **4-arm prioritization:** preserve all 4 arms (`47b6b09`, `bbc7204`, final `main`, `1579b02`), prioritizing **Point 3 (final optimized Zwaan) vs Point 4 (`llama.cpp 1579b02` oracle)** across `LC-2K / LC-8K / LC-16K / (LC-32K)` to avoid redundant compute spend; run Points 1 & 2 on `LC-2K` and `LC-16K` only if attribution of a delta is needed.
- **Placement policy comparison:** run **both** (a) **engine-specific native memory policies** (each engine allocates KV + expert cache under its own real default policy so native memory management is not distorted) and (b) **matched resource-budget control** (identical `vram_budget_mib` / `n_ctx` / `kv_type` ceiling). Never force artificial identical expert cache slot counts when that invalidates native memory-management comparisons.
- **Fail-closed admission reporting:** if any cell (`LC-16K` or `LC-32K`) does not fit, record explicit admission rejection, `free_vram_mib`, required KV/workspace bytes, host RAM available, and exact config rather than silently reducing `n_ctx`, truncating `n_pp`, or lowering KV precision.

#### Required Telemetry Fields (Scope 8)

| # | Field | Zwaan Collector / Field | Unmodified Oracle (`1579b02`) |
| ---: | --- | --- | --- |
| 1 | Actual populated context length | `n_pp` (verified `len(prompt_ids)`) | `n_prompt` logged |
| 2 | Configured context capacity | `n_ctx` (`>= n_pp + 64`) | `-c` / `n_ctx` logged |
| 3 | KV cache allocated & occupied bytes | `kv_mib` (`mem.kv_cache_bytes`) + occupied fraction (`n_pp / n_ctx`) | GGML buffer allocation log + occupied fraction |
| 4 | Expert cache capacity & occupancy | `ec_cap`, `ec_res`, `ec_arena_mib`, `ec_unused_vram_mib`, `ec_fill_ratio` | `N/A` (explicit `null`, no forced cache) |
| 5 | Expert cache hit/miss rates & evictions | `ec_hits`, `ec_misses`, `ec_hit_rate`, `ec_byte_weighted_hit_rate`, `ec_evictions`, `ec_promos_enq/done/fail` | `N/A` (`null`) |
| 6 | Host-backed expert placement | `offloaded_layers`, `ec_fallback_cpu_layers`, `ec_stg_host_mib`, `hw_op_offload_h2d_source` | `-ngl` / `--n-cpu-moe` / `n_cpu_moe` buffer map |
| 7 | Peak & steady GPU memory | `vram_delta_mib`, `vram_free_after_mib`, `vram_total_mib` + `nvidia-smi` sample | `nvidia-smi` + CUDA allocator log |
| 8 | Host RAM & storage `read_bytes` | `rss_mib`, `rss_anon_mib`, `rss_file_mib`, `/proc/self/io` `read_bytes`, read-only `mincore` (`john6666_telemetry.py`) | Same external `/proc` + `mincore` wrapper |
| 9 | Prefill throughput & TTFT | `prefill_tok_s`, `ttft_ms` | `pp` `t/s`, `ttft_ms` |
| 10 | Decode throughput & ITL | `decode_tok_s`, `itl_p50_ms`, `itl_p95_ms`, `itl_p99_ms` | `tg` `t/s` + per-token timing |
| 11 | Output hashes & numerical parity | `id_hash` (`SHA-256[:12]`); **explicitly tag fixed-history teacher-forced replay vs divergent free-run continuation** | Same `id_hash` + `llama_oracle_diff_diag` KL/cos/mad |
| 12 | Cold/warm state, trial order & backend paths | `trial_idx`, `order_tag`, `cold`/`warm`, `ec_mode`, `prefill_op_offload_enabled`/`reason`, `prefill_sched_splits`, `decode_sched_splits`, GPU clocks/temp/power | Same external metadata wrapper + GGML buffer assignment |

## 3. Execution Commands (Template — Run Only After Approval)

```bash
# Scope 1 (#127):
ZWAAN_EXPERT_CACHE_MODE=off ZWAAN_EXPERT_CACHE_SLOTS=0 python3 tools/validation/john6666_replay_diag.py --model "$QWEN4_SHARD1" --preset synthetic-64 --n-ctx 512 --reuses 3 --json-out "$OUT/order_fresh_512_ec_off.json"
python3 tools/validation/john6666_replay_diag.py --model "$QWEN4_SHARD1" --preset english-ref --n-ctx 512 --compare-modes --reuses 3 --json-out "$OUT/n1_cand_replay_eng.json"

# Scope 3 (#34 clean wheel):
python3 -m venv /tmp/zwaan-clean-wheel-venv
/tmp/zwaan-clean-wheel-venv/bin/pip install --no-index "$WHEELS"/zwaan_inference-*.whl "$WHEELS"/zwaan_inference_cuda-*.whl
(cd /tmp && /tmp/zwaan-clean-wheel-venv/bin/python "$REPO/tools/validation/cuda_startup_diag.py" --model "$OLMOE" --n-gpu-layers 99 --isolate-jit-cache --cuda-cache-maxsize 1073741824 --json-out "$OUT/s1_clean_wheel_jit.json")

# Scope 7 (matched 4-point suite; run per comparison point binary/lib/ggml dirs):
python3 tools/bench/nootxlm_sequence_harness.py --run-exp A --binary "$BENCH_BIN" --lib-dir "$LIB_DIR" --ggml-dir "$GGML_DIR" --model "$QWEN4_SHARD1" --out-dir "$OUT/nootxlm_4pt"
python3 tools/bench/state_reuse_and_benny_suite.py --emit-plan "$OUT/state_reuse_hybrid_plan.json" --architecture hybrid
python3 tools/bench/state_reuse_and_benny_suite.py --run-benny --binary "$BENCH_BIN" --lib-dir "$LIB_DIR" --ggml-dir "$GGML_DIR" --model "$QWEN4_SHARD1" --out-dir "$OUT/state_reuse_gpu"

# Scope 8 (capitaharlock long-context T4 matrix; run per n_pp/n_ctx pair and alternating order):
"$BENCH_BIN" --model "$QWEN4_SHARD1" --mode moe-cpu --ngl 99 --ctx 2560 --pp 2048 --gen 64 --trials 3 --expert-cache lfu --json-out "$OUT/lc_2k_zwaan.json"
"$BENCH_BIN" --model "$QWEN4_SHARD1" --mode moe-cpu --ngl 99 --ctx 8704 --pp 8192 --gen 64 --trials 3 --expert-cache lfu --json-out "$OUT/lc_8k_zwaan.json"
"$BENCH_BIN" --model "$QWEN4_SHARD1" --mode moe-cpu --ngl 99 --ctx 16896 --pp 16384 --gen 64 --trials 3 --expert-cache lfu --json-out "$OUT/lc_16k_zwaan.json"
# Optional if measured VRAM/RAM permits (fail-closed otherwise):
"$BENCH_BIN" --model "$QWEN4_SHARD1" --mode moe-cpu --ngl 99 --ctx 33280 --pp 32768 --gen 64 --trials 1 --expert-cache lfu --json-out "$OUT/lc_32k_zwaan.json"
```

## 4. Estimated GPU Wall-Time & CU Budget (Tesla T4)

Rate basis: measured PR `#131` final T4 session (`0.43 CU` / `14m12s` ≈ **`1.82 CU/hr`** on Colab T4).

| Campaign Segment | Scopes | Est. Wall Time | Est. CU | Notes |
| --- | --- | ---: | ---: | --- |
| **Core validation (`#127`, mixed-eval, `#34` wheel, C++ GPU tests)** | Scopes 1, 2, 3, 6 | `25–35 min` | `0.76–1.06 CU` | Includes 1st-run SM75 PTX JIT (`~2 min` OLMoE) + `memcheck` |
| **Isolated A/B & legacy delta (`Exp 1–6`)** | Scopes 4, 5 | `20–30 min` | `0.61–0.91 CU` | Point 2 vs Point 3 + `O2–O7` isolated A/Bs |
| **4-point matched baseline suite** | Scope 7 | `25–40 min` | `0.76–1.21 CU` | Points 1–4 across `nootxlm` + `state_reuse` |
| **Extended `capitaharlock` long-context matrix (`2K/8K/16K`, optional `32K`)** | Scope 8 | `30–55 min` | `0.91–1.67 CU` | Dominated by `16K`/`32K` prefill across repeated alternating trials (Point 3 vs Point 4 primary) |
| **Total consolidated campaign (incl. Scope 8)** | Scopes 1–8 | **`100–160 min`** | **`3.04–4.85 CU`** | **Recommend split into 2–3 guarded sessions (`<= 2.00 CU` per session)** |

## 5. Safety, Budget & Artifact Rules

- **Budget cap:** Hard-stop before exceeding maintainer-approved CU ceiling (split recommended: `<= 2.00 CU` per T4 session, `stats_deadline_s=720`, `hard_worker_stop_s=780`).
- **Thermal watchdog:** Abort session if GPU `>= 85 °C` or host CPU package `>= 92 °C`.
- **Artifact integrity:** Generate `manifest.json` with SHA-256 checksums for every output JSON/log, download & verify 100% of artifacts before terminating the runtime, and preserve `NOT TESTED` for any skipped or admission-rejected step.
- **No premature release:** Do **not** bump versions, tag `v0.1.2`, or upload wheels to PyPI until this campaign's pass/fail gates are reviewed.
