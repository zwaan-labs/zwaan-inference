# ZAEF — Zwaan Adaptive Elastic Foundations

Research umbrella for memory-elastic execution experiments evaluated under strict physical-GPU memory-safety, numerical parity, and zero-GGML-patch gates. No ZAEF mechanism is enabled by default, and no unproven performance or VRAM-saving claims are promoted into production docs.

For the broader research catalog, see [`../README.md`](../README.md). For release packaging, see [`../../releases/v0.1.1-alpha.1.md`](../../releases/v0.1.1-alpha.1.md).

## Engineering Boundaries

- **Unmodified GGML substrate:** `1579b02545274244eb159d204218d8dfab37baf0` (`0` patches).
- **Frozen public C99 ABI:** `include/zwaan_engine.h` remains unchanged (`47` core symbols, `SOVERSION 1`).
- **Owner layering:** Experimental coordinators sit strictly above `ZwaanBufferPool`, `PagedKvCache`, `ExpertCache`, and `RecurrentStateStore` rather than duplicating those owners.
- **Physical-GPU gating:** Safety (`compute-sanitizer`, ASan/LSan/UBSan, TSan) and matched parity gate every integration decision; negative results stay documented verbatim.

## Research Tracks

| Track | Production Status | Verdict | Key Outcome |
| --- | --- | --- | --- |
| **GLM Tier-B/C Elastic Memory** | **Opt-in, experimental, default-OFF** (`enable_glm_elastic=true` / `ZWAAN_GLM_ELASTIC=1`) | **GO (`v0.1.1-alpha.1` pre-release)** | Memory safety and `24/24` parity passed on Tesla T4; **no performance or VRAM-saving optimization claimed** (see trade-offs below) |
| **QST (Split-Tier Co-Execution)** | **Excluded from production engine** | **`NO-GO` (research-only)** | Wave 4 physically confirmed CUDA `Q8_1` / CPU `Q8_K` activation quantization seam; failed frozen numerical gates |

### GLM Tier-B/C Elastic Memory (Opt-In, Default-OFF)

- **Design:** Single fixed-base bipolar backing slab shared between `PagedKvCache` and `ExpertCache` (`backing_allocations: 2 -> 1`), guarded by monotonic ABA-safe chunk generations, per-stream fences, a non-borrowable KV reserve floor, bucketed hysteresis, and strict lock order (`PagedKvCache::mu_ < ExpertCache::promo_mu_ < GlmElasticCoordinator::mu_`).
- **Implementation files:** `engine/include_internal/zwaan_glm_elastic.h`, `engine/src/zwaan_glm_{bipolar,elastic,fence}.cpp`, `engine/src/zwaan_paged_kv_glm.cpp`, `engine/src/zwaan_qwen2_glm.cpp`, `engine/src/zwaan_expert_cache_{elastic,bipolar}.cpp`.
- **Verified evidence (Tesla T4 `sm_75`, CUDA `13.0.88`, `OLMoE-1B-7B-0924-Instruct-Q4_0`, `n_ctx=512`, `pp=16`, `gen=24`, `max_ec_slots=256`):**
  - `compute-sanitizer` `4/4` (`0` errors/hazards), live GPU ownership `218/218`, canonical OpenMP-free ASan/LSan/UBSan `6/6`, 2-thread TSan `0` warnings.
  - `24/24` exact greedy parity across pre-, during-, and post-resize phases; `EC -> KV = 2 MiB`, `KV -> EC = 864 MiB`, `6` mid-decode resizes (`p50=102 us`, `p95=215.25 us`, `p99=223.05 us`, `max=225 us`), `live_reacquire_recovery_ok=true`.
- **Honest trade-offs & limitations (not hidden):**
  - **`driver_vram_returned_bytes = 0`:** Reclaimed space stays inside the single fixed slab and is not returned to the CUDA driver.
  - **`+46.0 MiB` peak VRAM (`+3.56%`):** At small `n_ctx=512, max_ec_slots=256`, pre-reservation raised peak VRAM from `1292.875` to `1338.875 MiB`.
  - **`-10.3%` committed throughput & tail spike:** `committed_tok_s` moved from `28.30` to `25.39 tok/s`, `ITL p99` from `45.25` to `170.34 ms`, and `split_static_rebuilds` from `1` to `5`.
  - **Fail-closed exclusions:** Declines multi-group `ExpertCache`, UMA backends, heterogeneous CPU-KV/GPU-EC, `z10f_hybrid`, unsupported KV dtypes, excessive alignment overhead, and `SpecTx`.
  - **Hardware scope:** Physically tested only on Tesla T4 `sm_75` (Linux `x86_64`); SM 80/86/89/Blackwell, Windows CUDA, Metal, and Vulkan GLM runs are untested.

### QST — Split-Tier Co-Execution (Research-Only, `NO-GO`)

- **Decision:** Excluded from the production engine (`production_integration=false`). `full_vram_qst`, `coupled_ffn`, `cptr_standalone`, and `sampling_argmax_shortcut` remain `NO-GO_DISABLED` / `HARD_OFF`.
- **Wave 4 Tesla T4 findings (`seam_verified_physically=true`):**
  - Confirmed physical CUDA `Q8_1` vs. CPU `Q8_K` activation quantization seam across `f16` (`2.97e-4`), `q4_0` (`4.66e-4`), `q4_K` (`1.22e-3` / `1.42e-3`), and `q6_K` (`1.22e-3` / `1.39e-3`).
  - `q4_K` RowSplit failed numerical gate (`max_abs=0.001478 > 0.001`, `cosine=0.99999915`, `argmax_match=true`).
  - `q6_K` LmHeadArgmax (`vocab=151936`) failed both numerical and argmax gates (`max_abs=0.001460 > 0.001`, `argmax_match=false` at tight margin `2.09e-4`).
  - Token flip buckets: `0/256` at margins `>= 0.005`, `47/256` (`18.4%`) at `0.001`, `81/256` (`31.6%`) at `0.0005`.

## Raw Reports & Provenance (Unmodified)

- **Full R4.3 validation report:** [14-r4-3-physical-gpu-validation-results.md](14-r4-3-physical-gpu-validation-results.md)
- **Wave 1–5 raw logs, JSON outputs & manifests:** [`results/colab-r43-physical/`](results/colab-r43-physical/) (`remote_provenance.json`, `remote_provenance_w13.json`, `hw_fingerprint.json`, `cu_accounting.json`, `wave1_mb2_*`, `wave2_glm_ownership.log`, `wave3_glm_e2e.*`, `wave4_qst_parity.*`, `wave5_*`)
- **Canonical OpenMP-free 2-thread TSan log:** [`results/r4_3_tsan_canonical_noomp_2thr.log`](results/r4_3_tsan_canonical_noomp_2thr.log)
