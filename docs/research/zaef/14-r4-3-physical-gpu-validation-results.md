# ZAEF R4.3 — Wave 1–5 Physical GPU & Canonical Sanitizer Validation Results

Date: 2026-12-30  
Branch: `research/zaef-r0-r2`  
Target Pre-Release: `v0.1.1-alpha.1` (GLM Tier-B/C opt-in experimental, default-OFF)

## 1. Independent Decisions

| Track | Verdict | Rationale |
|---|---|---|
| **GLM Tier-B/C Elastic Memory** (opt-in, default-OFF, experimental) | **GO (`v0.1.1-alpha.1` pre-release)** | Wave 1 (4/4 `compute-sanitizer`, `0` errors/hazards, `NEG-12=4080`), Wave 2 (`test_zwaan_glm_ownership --require-gpu` `pass=218 fail=0`), Wave 3 (real `OLMoE-1B-7B-0924-Instruct-Q4_0` `24/24` exact parity across pre/during/post resize, `backing_allocations: 2 -> 1`, bidirectional transfers, `live_reacquire_recovery_ok=true`), Wave 5 (canonical OpenMP-free ASan/LSan/UBSan 6/6, `lsan_verified=true`, `0` errors), and prior canonical 2-thread TSan (`0` warnings). Performance/VRAM trade-offs disclosed below. |
| **QST (Split-Tier Co-Execution)** | **NO-GO (research-only, excluded from engine)** | Wave 4 confirmed the physical CUDA `Q8_1` / CPU `Q8_K` activation quantization seam on Tesla T4 (`seam_verified_physically=true`). Both `q4_K` RowSplit (`max_abs=0.001478 > 1e-3`) and `q6_K` LmHeadArgmax (`vocab=151936`, `max_abs=0.001460 > 1e-3`, `argmax_match=false` at tight margin `2.09e-4`) failed frozen numerical gates (`RC=1`, `num_gates=0`). QST stays out of production and does not block GLM alpha. |

## 2. Exact Provenance (Engine SHA vs Test/Runner SHA)

- **Engine code commit (unchanged across all waves):** `c58e50846fc9d100ff336695c04bafa3a8b00789`
  - `engine` tree SHA-1: `02e144a4efe92a930f444d093870d8f9e8ebace0`
  - `include` tree SHA-1: `d9ef653bdc4e765d126ba65a24956e6e9f417fe3` (0-byte diff vs `547cedc`, `ZWAAN_ENGINE_ABI_VERSION 1u`)
  - `experiments/zaef/cpp` tree SHA-1: `aa46bd79a0b6aa32892a5afb9cdf2b0b61a0e0fc`
- **Wave 1 & Wave 3 run commit:** `8322156e6ac1945480aeb93486199cc55683846d`
  - `tests` tree SHA-1: `da68e34e39e68a6261ead3b07d6c842705aa5bd4`
  - `runner_file_sha256`: `d6e9806fa58fe0d40681c04e87e5406841fefbf877f48d78972097df3883dc15`
  - `zwaan_archive_sha256`: `3f081d64068bded2fae5f2ace619c2ee3d0f217c8cfa20da671002d6211122b0`
  - Provenance manifest: [remote_provenance_w13.json](results/colab-r43-physical/remote_provenance_w13.json)
- **Wave 2, 4 & 5 run commit:** `4fcd214e0095013ed9d04253ef8eef036eaa9ab6` (includes test-only fixture fix `b4eeb70` changing Wave 2's tiny GPU OLMoE fixture from `head_dim=16` to CUDA FlashAttention-compatible `head_dim=64`)
  - `tests` tree SHA-1: `b3b9ac6b7e84371bbad456eea45b45ed845d4ed5`
  - `runner_file_sha256`: `9403dda70f4efb22307c836935552339e2534542390d89f5e9544c22df8f1e46`
  - `zwaan_archive_sha256`: `ffd804f355d36b79a1f063d93e0b654e93ed1d173208d5c0f32280af50f6af7f`
  - Provenance manifest: [remote_provenance.json](results/colab-r43-physical/remote_provenance.json)
- **Canonical GGML substrate (clean detached checkout, zero patches):**
  - Commit: `1579b02545274244eb159d204218d8dfab37baf0`
  - `ggml` git tree SHA-1: `6ae59e0a8438b1aee132e1452ed885e7f4d8ca3b`
  - `ggml` source SHA-256: `115dd8dde64de82496085f5e37f74e62225a22a4b33cbb6f0cd008a49e5cd0b4` (`1716` files)
  - `release_no_libgomp`: `true`, `asan_no_libgomp`: `true`
  - Dirty local `scratch/llama.cpp-v240` untouched (`status -s` SHA-256: `a10c873d9e0736133ac3c3867af81c2e7f1078b2958594c0a851e7560375989f`)
- **Pinned Wave 3 Model:** `allenai/OLMoE-1B-7B-0924-Instruct-GGUF` rev `02ab6ea6894a8418eb14f6d8ee1bfb08bd298080`, `olmoe-1b-7b-0924-instruct-q4_0.gguf` (`3,928,037,856` B, SHA-256 `361e8d83f0820e50d0ed1a13b10586ed9f476d99dcaf6aafd14f07e11840b22b`)
- **Hardware & Toolchain (Colab T4 High-RAM):**
  - GPU: `Tesla T4` (`sm_75`, driver `580.82.07`, `15360 MiB` total / `14912-14913 MiB` free, `70 W`)
  - CPU / RAM / Disk: `8` logical vCPUs (`usable_cpus_effective=8`), `52214 MiB` RAM (`50735 MiB` avail), `235.57 GiB` disk free
  - Compiler: `g++ 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.2)`, `nvcc 13.0.88`, `Compute Sanitizer 2025.3.1.0`
  - Release CUDA `.so` SHA-256 (`8322156` Wave 1/3): `libggml-base.so.1.2.0=6b10633580651b7a3169643bbc021b07b4a5d8b1356e004dba55b346649305ac`, `libggml-cpu.so=f4462e88ff33c4ff3aabd1fccef0f77eb46c49fd766a888b454d4ceeb52b17f9`, `libggml-cuda.so=5c4d051b5f29019b77235604045bfc11ade6bea9b86c25ff39077710f63e11f2`, `libggml.so.1.2.0=7d7957aa68dd45152b153da8807cd1a9a0bc02c711f2bab45e3c73953d7f4975`
  - Release CUDA `.so` SHA-256 (`4fcd214` Wave 2/4): `libggml-cuda.so=ff83c8c6919d55f13f9330168e8d7af70d256fd0f6b520035602dc8dc7d25acb` (other 3 identical)
  - ASan `.so` SHA-256 (`4fcd214` Wave 5): `libggml-base.so.1.2.0=53d9b54d32b41732da935cbcfffd74443475254dbdad30ab333f129b066683d3`, `libggml-cpu.so=b49bffc62739995ac49753a149888f03e851538ecf4dc5d6a481230cf4c99e2b`, `libggml.so.1.2.0=ca6b3c822add7829ff4b4decb6bd1903707fed53cd01083c2bb19c48c51371c5`

## 3. Physical GPU Execution & Memory Safety

### Wave 1 — MB2 `compute-sanitizer` (4/4 PASS, `8322156`)

| Tool | Result | Errors / Hazards | Assertions | NEG-12 Mismatches | Negative Controls | Fixed Addr / Dynamic Churn |
|---|---|---|---|---|---|---|
| `memcheck` | PASS | `0 errors` | `321/321` (`fail=0`) | `4080` | `10/10` | `true` / `0 MiB` (`addr_changes=0`) |
| `racecheck` | PASS | `0 hazards (0 errors, 0 warnings)` | `321/321` (`fail=0`) | `4080` | `10/10` | `true` / `0 MiB` (`addr_changes=0`) |
| `synccheck` | PASS | `0 errors` | `321/321` (`fail=0`) | `4080` | `10/10` | `true` / `0 MiB` (`addr_changes=0`) |
| `initcheck` | PASS | `0 errors` | `321/321` (`fail=0`) | `4080` | `10/10` | `true` / `0 MiB` (`addr_changes=0`) |

Raw outputs: [memcheck](results/colab-r43-physical/wave1_mb2_memcheck.log), [racecheck](results/colab-r43-physical/wave1_mb2_racecheck.log), [synccheck](results/colab-r43-physical/wave1_mb2_synccheck.log), [initcheck](results/colab-r43-physical/wave1_mb2_initcheck.log).

### Wave 2 — Live GPU Ownership, Event/Fence & Reacquire (`4fcd214`, test `b4eeb70`)

- First pass (`8322156`): `198/199` passed; line 865 failed because `TinyOlmoeSpec` used `head_dim=16`, which CUDA FlashAttention rejects (`>=32`), triggering intentional `Z77-FAOFF-01` fail-closed refusal. Zero engine defect.
- Re-run with `head_dim=64` fixture (`b4eeb70`): **PASS** (`RC=0`, **`pass=218 fail=0`**) on Tesla T4 (`admitted_bipolar_physical`, `arena_mib=6`, `unused_mib=0`), covering real `ggml_backend_event_t`, pending fence retirement, active lookup/pin/reclaim, and live GPU `MoESplitDecodeExecutor::reacquire_buffers()` failure/recovery.
- Raw log: [wave2_glm_ownership.log](results/colab-r43-physical/wave2_glm_ownership.log).

### Wave 5 — Canonical CPU-Only OpenMP-Free ASan / LSan / UBSan (`4fcd214`)

All 6 binaries passed with `no_libgomp=true`, **`lsan_verified=true`**, `lsan_ptrace_blocked=false`, zero ASan/LSan/UBSan findings ([wave5_asan_summary.json](results/colab-r43-physical/wave5_asan_summary.json), [wave5_canonical_asan_lsan_ubsan.log](results/colab-r43-physical/wave5_canonical_asan_lsan_ubsan.log)):

- `test_zwaan_glm_elastic`: `RC=0`, `pass=1138 fail=0`
- `test_zwaan_glm_integration --threads 2`: `RC=0`, `pass=162 fail=0`
- `test_zwaan_glm_ownership`: `RC=0`, `pass=196 fail=0`
- `mb2_glm_sanitizer_harness --self-test-cpu`: `RC=0`, `pass=173 fail=0`, `neg_gpu_mismatches=4080`
- `bench_zaef_glm_e2e --self-test-cpu`: `RC=0`, `parity=16/16 ok=1`, `xfer_ec2kv=8192`
- `mb1_r4_qst_parity_sweep --self-test-cpu --threads 4`: `RC=0`, `PASS`

Prior canonical OpenMP-free 2-thread TSan (`c58e508`): `0` warnings ([r4_3_tsan_canonical_noomp_2thr.log](results/r4_3_tsan_canonical_noomp_2thr.log)).

## 4. Ownership Transfers, Correctness & Measured Performance (Wave 3 — Real OLMoE-1B-7B-Q4_0)

Source: [wave3_glm_e2e.json](results/colab-r43-physical/wave3_glm_e2e.json), [wave3_glm_e2e.log](results/colab-r43-physical/wave3_glm_e2e.log) (`--ngl 999 --n-ctx 512 --prompt-tokens 16 --gen-tokens 24 --max-ec-slots 256 --threads 4`).

### Correctness & Ownership Transfers

- **3-phase matched greedy parity:** **`24/24` exact match** (`pre_resize`: `8/8`, `during_resize`: `8/8`, `post_resize`: `8/8`).
- **Admission & physical sharing:** `glm_active=true`, `physical_sharing_active=true`, `admission_reason=admitted_bipolar_physical`, `invariants_ok=true`, `stw_fallbacks=0`, `dynamic_churn_bytes=0`, `slab_addr_changes=0`, `live_reacquire_recovery_ok=true`.
- **Backing allocations:** `2` (OFF) → **`1` (ON)** (single shared bipolar slab).
- **Bidirectional transfers:** `EC -> KV = 2,097,152 B` (`2 MiB`), `KV -> EC = 905,969,664 B` (`864 MiB`).
- **Internal reclaimable vs driver VRAM:** `internal_reclaimable_bytes = 966,786,816 B` (`922 MiB`); `driver_vram_returned_bytes = 0` (internal reuse within the fixed slab, not returned to the CUDA driver).
- **Elastic resizes:** `6` mid-decode resizes (`p50=102 us`, `p95=215.25 us`, `p99=223.05 us`, `max=225 us`).

### Measured Performance (OFF vs ON, Single Config)

| Metric | GLM OFF (STW) | GLM ON (Bipolar) | Delta / Notes |
|---|---|---|---|
| `peak_vram_mib` / `steady_vram_mib` | `1292.875 MiB` | `1338.875 MiB` | `+46.0 MiB` (`+3.56%`; pre-reserved slab at `n_ctx=512, max_ec_slots=256`) |
| `peak_pool_active_mib` | `64.0 MiB` | `930.25 MiB` | Includes unified bipolar slab accounting |
| `committed_tok_s` | `28.30 tok/s` | `25.39 tok/s` | `-10.3%` due to 6 mid-decode resizes and split graph rebuilds |
| `ITL p50 / p95 / p99 / max` (ms) | `34.83 / 37.39 / 45.25 / 47.57` | `30.44 / 47.60 / 170.34 / 206.38` | Faster median, tail spike on resize steps |
| `split_static_rebuilds / nkv / step_reuses` | `1 / 1 / 23` | `5 / 2 / 20` | Bucket epoch `99`, real split graph counters |
| `ec_hits / ec_misses` (hit rate) | `115 / 2957` (`3.74%`) | `124 / 2948` (`4.04%`) | Cold 24-token run |

## 5. Wave 4 — QST Research Results (Independent — NO-GO)

Source: [wave4_qst_parity.json](results/colab-r43-physical/wave4_qst_parity.json), [wave4_qst_parity.log](results/colab-r43-physical/wave4_qst_parity.log) (`CUDA_PHYSICAL`, `usable_cpus_effective=8`, `worker=4`, `cpu=4`, `lm_vocab=151936`, reusable persistent worker thread).

- **NEG-14 seam confirmed physically (`seam_verified_physically=true`):** `f16` (`2.97e-4`), `q4_0` (`4.66e-4`), `q4_K` (`1.22e-3`, `cpu_q=1.42e-3`), and `q6_K` (`1.22e-3`, `cpu_q=1.39e-3`) all classified as `cuda_cpu_act_quant_seam`.
- **`q4_K` RowSplit (`alpha*=0.8224`, `effective_alpha=0.8193`):** `max_abs=0.001478 > 0.001` (fail), `cosine=0.99999915`, `argmax_match=true` (`16553`), `coexec_wall_ms=0.4155`.
- **`q6_K` LmHeadArgmax (`vocab=151936`, `alpha*=0.8073`):** `max_abs=0.001460 > 0.001` (fail) AND `argmax_match=false` (`13629` vs `121466`/`132569`, `top1_margin_ref=2.09e-4`).
- **Token flip buckets:** `0/256` at margins `3.0`, `0.5`, `0.05`, `0.005`; `47/256` (`18.4%`) at `0.001`; `81/256` (`31.6%`) at `0.0005`.
- **Policy gates preserved:** `production_integration=false`, `full_vram_qst=NO-GO_DISABLED`, `coupled_ffn=NO-GO_DISABLED`, `cptr_standalone=NO-GO_DISABLED`, `sampling_argmax_shortcut=HARD_OFF` (`samp_gate=PASS`).

## 6. Known Limitations & Unsupported Configurations (Alpha Disclosure)

- **Default-OFF opt-in:** GLM Tier-B/C is disabled unless explicitly enabled (`enable_glm_elastic=true` or `ZWAAN_GLM_ELASTIC=1`).
- **Fail-closed admission:** Declines multi-group ExpertCache, UMA backends, heterogeneous CPU-KV/GPU-EC, `z10f_hybrid` architectures, unsupported KV dtypes, excessive alignment overhead, and speculative decoding (`SpecTx`) combinations.
- **No VRAM return to CUDA driver:** `internal_reclaimable_bytes` stays inside the single fixed slab (`driver_vram_returned_bytes=0`). At small `n_ctx` (`512`) with large `max_ec_slots` (`256`), pre-reservation increased peak VRAM by `+46 MiB` vs STW; real savings target memory-pressured long-context regimes.
- **Resize tail latency & throughput cost:** Mid-decode bucket-crossing resizes trigger split graph rebuilds (`1 -> 5`), lowering committed tok/s (`28.30 -> 25.39`, `-10.3%`) and raising ITL p99 (`45.25 -> 170.34 ms`) on the 24-token OLMoE probe.
- **Hardware coverage:** Physically verified only on NVIDIA Tesla T4 (`sm_75`, CUDA 13.0) + Linux x86_64 CPU. SM80/SM86/SM89/Blackwell, Windows CUDA, Metal, and Vulkan physical GLM runs are untested backlog items.
- **QST excluded:** Not integrated into the engine; remains research-only NO-GO.

## 7. Colab Compute Unit Accounting

| Run | Purpose | Result | CU Delta | Terminated |
|---|---|---|---|---|
| `task-1822` | T4 archive dry-run (omitted `tools/`/`argus_cache/`) | ERROR (fixed in `e58fee6`) | `0.65` | `true` |
| `task-1884` | T4 build check (sticky `nvcc -x cu` on `.o`) | ERROR (fixed in `1dc315a`) | `0.70` | `true` |
| `task-2002` | T4 full run (VM dropped during Wave 5) | TRANSPORT_FAILURE | `0.79` | released (verified `0` active later) |
| `task-2110` | T4 Wave 1–3 captured via incremental downloads | Wave 1 & 3 PASS, Wave 2 `head_dim=16` | `0.77` | `true` |
| `task-2198` | T4 Wave 2, 4, 5 (`4fcd214`, 240s keepalive) | **GLM_PASS_QST_FAIL** (W2/W5 PASS, W4 NO-GO) | `0.84` | `true` |
| **Total** | | | **`3.75 CU`** | **`Active assignments: 0`** |

Final account balance after cleanup: `974.92 CU`, `Usage rate: 0.00/hr`, `Active assignments: 0`.
