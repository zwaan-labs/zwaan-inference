# Benchmark Methodology

Zwaan applies strict evidence rules before citing any latency, throughput, or memory improvement.

## Core Principles

1. **Separate Execution Tracks:**
   - **Zwaan Native Engine** (`libzwaan_native_engine.so`, zero `libllama`)
   - **Patched Reference Engine** (`libzwaan_engine.so` / patched `llama-server`)
   - **Vanilla Upstream `llama.cpp`** (unpatched pinned revision)
   Never present a patched-internal A/B test as a vanilla upstream comparison.
2. **Matched vs. Best-Supported Configurations:**
   - *Matched:* identical model and prompt files (with recorded SHA256 hashes), token IDs, KV dtype, context, `ngl`, threads, batch/ubatch, and sampling.
   - *Best-supported:* each engine uses its strongest verified configuration under the same hardware and quality gate.
3. **Cold vs. Warm & Thermal/State Control:**
   - Always measure reboot-cold / page-cache-dropped runs and warm RAM-resident runs strictly separately.
   - Alternate engine execution order across paired trials under controlled thermal and machine state; record idle host RSS/PSS and device VRAM baselines before measuring peak deltas.
   - Never divide a cold baseline by a warm candidate.
4. **Statistical Honesty:**
   - Run at least 3 paired or ABBA-balanced trials per arm.
   - Report sustained decode throughput, median, min, max, stdev/CV, and **disclose every outlier** (e.g., thermal throttling or desktop swap events).
5. **Correctness Gates Performance & Divergence Classification:**
   - Logits parity, token-level output comparison with exact first divergence, KV state comparison, tokenizer parity, and multi-chunk perplexity regression checks (where applicable) must pass before recording a speedup.
   - Classify each divergent generation explicitly as `EXACT_MATCH`, `NUMERICAL_VARIATION`, `NEAR_TIE_CANDIDATE`, `STATE_CORRUPTION`, or `UNEXPLAINED`, recording first divergent position, baseline/candidate top-k logits, top-1/top-2 margins, selected-token deltas, max_abs/RMS/rel_l2, execution shape, KV representation, hardware/backend, and matched-shape `alpha.4` oracle result. Never dismiss a divergence solely from a small top-2 margin.
   - For continuous batching (`z3_bench`), report offered/admitted/completed/rejected/cancelled counts, alternating arm order, TTFT including and excluding queue time, queue wait, ITL, e2e p50/p95/p99, goodput under explicit SLA, graph execution count, mixed-batch steps, effective batch occupancy, scheduler overhead, reserved vs live KV bytes, and peak RSS/VRAM deltas above idle.
   - Reproducible cross-engine protocols and independent hardware reproductions (e.g., pending external Nootxlm protocol/run sheet; [Hugging Face discussion](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039/6)) supplement local baselines before claiming cross-engine superiority. External state-reuse ratios reported without a confirmed `"cost"` definition (e.g., Benny Labs HF thread reply `#9`, `0.26x`/`0.15x`/`0.19x`, `35%` smaller / `9%` slower writes) are recorded as unverified community observations, not Zwaan claims or mandatory targets.
6. **Epistemic Tagging:**
   - Every reported result is tagged `VERIFIED` (measured directly with raw JSON/log artifact), `INFERRED`, `HYPOTHESIS`, or `NOT TESTED`.

## Raw Evidence Ledger

All historical ARGUS and current Zwaan measurement artifacts live under [`docs/measurements/`](../measurements/README.md). Historical JSON logs are preserved unmodified for reproducibility.
