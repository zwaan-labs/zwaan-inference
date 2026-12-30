# Compact Physical Tesla T4 Validation Plan — John6666 Feedback + Pre-Alpha.2 Gate

**Status:** **NOT RUN** (scheduled to combine with pre-Alpha.2 verification once Rust-first R3–R5 settles; do **not** launch GPU/Colab without explicit maintainer approval).

**Reference review:** John6666 independent `v0.1.0-beta.6` report:
<https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2>

## Hardware, Model & Safety Guards
- **GPU:** Colab Tesla T4 (SM 7.5, ~14,913 MiB engine-reported VRAM, driver 580.x), Linux x86-64.
- **Models:**
  1. `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad` (`UD-Q4_K_M`, 2 shards: `d37d1909...`, `419b9385...`).
  2. `OLMoE-1B-7B` `Q4_0` (for cold CUDA startup / SM75 PTX JIT isolation).
- **Thermal watchdog:** Call `env_telemetry.check_thermal_gate()` before every block (`gpu_temp_c < 75C`, `cpu_temp_c < 80C`; abort at `gpu >= 90C` or `cpu >= 95C`).
- **OS page cache rule:** Never run `drop_caches`; preserve trial order and record read-only `mincore(2)` + `/proc/self/io` `read_bytes` deltas inside each worker.
- **Repetition guard:** Never treat single-token degenerate repetition (e.g. `62x` token `15`) as a throughput speedup.

## Test Matrix (7 Required Axes)

| # | Axis | Baseline (`origin/main` / `v0.1.0-beta.6`) vs Patched (`PR #1` + Draft `PR #2`) | Exact Command / Env | Primary Evidence Collected |
| --- | --- | --- | --- | --- |
| 1 | **Baseline vs Patched** | Run matrix on baseline wheel/build, then on patched build (PR #1 + Draft PR #2) in fresh processes on same VM | `ZWAAN_DEVICE_BACKEND=cuda`, `ZWAAN_CPU_REPACK=0`, `ZWAAN_SPLIT_TIMERS=1`, `n_gpu_layers=99`, `n_cpu_moe=1` | `ttft_ms`, `decode_tok_s`, `input_token_hash`, `output_token_hash`, `hw_op_offload_h2d_source` |
| 2 | **512 / 2048 Creation Order** | Two fresh workers: Order A (`2048 -> 512`), Order B (`512 -> 2048`) using `synthetic-64` (`713de0f31ef2`) | `john6666_replay_diag.py --preset synthetic-64 --n-ctx {512,2048} --n-gpu-layers 99 --n-cpu-moe 1 --reuses 3` | First output ID (`13` vs `220`), `prefill_sched_splits`, `decode_sched_splits`, `compute_workspace_gpu` after prefill vs decode |
| 3 | **Fresh vs Reused Context** | `A_fresh`, `A_reuse_1..3` (via `ctx.reset()`), `B_fresh`, `C_fresh` on same model load | Same runner (`--reuses 3`), plus `z5_native_bench --trials 4 --no-warmup` | Drift across `reset()` vs repeatability of `A/B/C fresh`; `ec_res_start` before each trial |
| 4 | **Fixed-History LFU vs OFF Replay** | Teacher-forced `english-ref` (`cf95cb410179`, verbatim 64-token `reference`) in isolated workers for `off` vs `lfu` (`2048` slots) | `john6666_replay_diag.py --preset english-ref --n-ctx 2048 --n-gpu-layers 99 --n-cpu-moe 1 --compare-modes --capture-all-logits --json-out replay_t4.json` | Mismatch steps (`13, 14, 28, 30, 50`), top-5 logits, top-1/top-2 margins, mutual chosen-token scores/ranks, `execution_path_isolated` + `confounding_factors`. Evaluates whether `reset()` residency persistence causes unacceptable drift without assuming persistence is a bug a priori. |
| 5 | **Adaptive vs ForceOn vs ForceOff** | Fresh workers with `ZWAAN_SCHED_OP_OFFLOAD={auto,0,1}` at `n_ctx=512`, `synthetic-64`, `n_threads=4` (and `n_threads_batch={4,8}`) | `john6666_replay_diag.py --preset synthetic-64 --n-ctx 512 --n-gpu-layers 99 --n-cpu-moe 1` with `ZWAAN_PARITY_TRACE_LAYERS=1` on a single prefill pass | First diverging layer (`0..39`) between `13` and `220`; resolve Zwaan-vs-`llama.cpp` `oo=0/1` inversion; confirm `auto` stays on `cost_model_keep_cpu` using pageable H2D on patched build |
| 6 | **Storage I/O & Expert Residency Telemetry** | Replay John6666's Block 0 (`2048,512,eng` LFU) -> Block 1/2 (OFF) -> Block 3 (`512,2048,eng` LFU) -> Block 4 (`2048` LFU) | `z5_native_bench --mode moe-cpu --ngl 99 --ctx 2048 --pp 64 --gen 64 --kv f16 --attn auto --threads 4 --threads-batch 4 --trials 4 --no-warmup --expert-cache lfu --expert-cache-slots 2048 --emit-per-token-latency` + `john6666_telemetry.classify_zero_read_variance()` | `pid`, `trial_order`, `proc_io_read_bytes_{prefill,decode,total}` (`null` vs `0`), read-only `mincore` before/after, `ec_res_start`, `ec_trial_{hits,misses,promos_done,evictions}`, `itl_ms` p50/p95/p99, `degenerate_repetition`, clocks (`null` when unavailable) |
| 7 | **CUDA Startup & Install Check** | (a) Clean venv `pip install "zwaan-inference[cuda]"` vs `--no-deps`; (b) Cold vs warm `OLMoE` worker with isolated temp `CUDA_CACHE_PATH` (never touches `~/.nv`) | `cuda_startup_diag.py --model <OLMoE-Q4_0.gguf> --n-gpu-layers 99 --n-cpu-moe 1 --isolate-jit-cache --json-out cuda_startup_t4.json` | `install_mode`, `dt_needed`, `linux_glob_hazards`, `cuobjdump` `sm_75` PTX/ELF status, per-phase `wall_ms` + `read_bytes_delta` + `majflt_delta`, `cold_minus_warm_{ctx_create,first_prefill}_ms`, `cache_files_added_{cold,warm}` |

## Acceptance Gates (Pre-Registered)
- **Adaptive `op_offload` fix:** On `UD-Q4_K_M` mmap weights (`cpu_exp_pageable_bytes > 0`, `cpu_exp_pinned_bytes == 0`), patched `auto` reports `hw_op_offload_h2d_source="pageable"`, keeps `prefill_op_offload_enabled=0` across `n_ctx=512` and `2048` at `n_threads=4`, and eliminates the `1.4s -> 4.4s` TTFT jump.
- **Scheduler telemetry fix:** After split decode, `last_sched_splits == 0`, `decode_sched_splits == 0`, `last_eval_used_split_exec == true`, `prefill_sched_splits` retains the prefill count, and `compute_workspace_gpu` never drops falsely to `0` while `split_exec` / `hybrid_split_exec` holds VRAM.
- **Numerical parity gate:**
  - `argmax_readback_mismatch_count == 0` on every trial.
  - Record exact first diverging layer (`0..39`) and top-5/mutual logits for `13` vs `220` (`oo=0` vs `oo=1`) and English replay `13/30/50`. Zero tolerance relaxation.
  - Classify Block 4 R1 vs R2 zero-`read_bytes` variance via `classify_zero_read_variance()` (`ec_res_start`/churn vs clocks vs unattributed jitter).
- **Linux CUDA 12 discovery:** Clean venv `zwaan-inference[cuda]` loads CUDA without manual `LD_LIBRARY_PATH` edits, and CUDA 12 plugin never preloads `.13` when both `.12` and `.13` coexist.
- **SM75 startup attribution:** Confirm whether `OLMoE` cold TTFT drops sharply on warm second worker with `cache_files_added_warm == 0` and low `read_bytes_delta`.

## Output Artifacts to Save After Approval & Execution
Store raw JSON/JSONL logs under `docs/measurements/john6666-t4-validation/` with git SHA, driver version, wheel SHA-256, thermal gate snapshots, and exact command lines.
