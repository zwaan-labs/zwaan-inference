# Z5 Competitive Architecture Study — FerrousLLM & Reference Engines (`#72`)

> **Date:** 2026-12-22  
> **Tracking Issue:** `#72` (informs Z5 `#29` and Z6 `#33`/`#34`)  
> **Epistemic Status:** Source-level audit (`[DOĞRULANDI]` for inspected source lines; `[TEST EDİLMEDİ]` for upstream benchmark claims and Windows-only binaries). **Zero third-party code copied into Zwaan.** No unreviewed third-party build scripts or binaries were executed.

## 1. Pinned Reference Repositories

| Repository | Pinned Commit SHA | License / Notice | Audit Scope |
| --- | --- | --- | --- |
| [`rohitrppatil9188/ferrous-llm`](https://github.com/rohitrppatil9188/ferrous-llm) | `e0fa06ac77e11f03ab16c3b9030ef09276437fcc` | `Apache-2.0` (no `NOTICE` file present) | Full source read: `Cargo.toml`, `build.rs`, `src/tiered.rs`, `src/cuda.rs`, `src/spec.rs`, `src/dflash2.rs` (hdr), `src/qwen4.rs` (routing/graph/prefetch), `kernels/{common.cuh,attention.cu,ops.cu,quant_gemv.cu,qwen4.cu}`, `DESIGN.md`, `PROJECT_STATE.md`, `HEAD_TO_HEAD_BENCHMARK.md`, `BENCHMARKS_V2.md` |
| [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (upstream HEAD) | `de66854b32405bd7a174e32a4b7f6782cc960ed9` | `MIT` | `#35` (`fattn-mma-f16.cuh`), `#36` (`mmq.cu`), MoE cache PR tracking (`#34602`, `#35172`, `#35306`, `#35485`) |
| `ggml-org/llama.cpp` (Zwaan pinned substrate) | `1579b02545274244eb159d204218d8dfab37baf0` | `MIT` | Local substrate (`common/arg.cpp` `--moe-cache-mib`, `--moe-cache-cpu-share`), `#35`/`#36` repros |
| [`vllm-project/vllm`](https://github.com/vllm-project/vllm) | `af29fcd74e3b5c26696e243227f9719f06afd4a1` | `Apache-2.0` | Layer-wise `--cpu-offload-gb` vs. EPLB expert-load statistics RFCs |
| [`sgl-project/sglang`](https://github.com/sgl-project/sglang) | `31290385b618978407e15314042cbe9cf40af727` | `Apache-2.0` | HiCache L1/L2/L3 hierarchical KV offloading; Paged Experts discussions |
| [`flashinfer-ai/flashinfer`](https://github.com/flashinfer-ai/flashinfer) | `7bfe2eb0c69a13f344ca6093da7d30a0cf3d8c74` | `Apache-2.0` | Paged KV wrappers (`BatchDecodeWithPagedKVCacheWrapper`), `cutlass_fused_moe` |
| Prior Zwaan references (`jesdga95/basalt`, `shifulegend/project-zero`) | `709fb5c` / `ebb87b1` | `MIT` | Decayed-freq LRU, `admit_margin`, `Homes` planner, multi-threaded L3-exceeding DDR probing (already summarized in `z4-architecture-matrix.md` and `docs/research/project-zero-cpu-inference.md`) |

---

## 2. FerrousLLM Source-Level Deep Dive (`e0fa06ac`, `v0.3.1`, `26,446` LOC)

### 2.1 Reality Check: Implemented vs. Experimental vs. Discrepant Claims

- **Pure Rust, 0 crates (`Cargo.toml`):** Confirmed (`[dependencies]` empty). **Strictly Windows-only** in practice: `src/tiered.rs` imports Win32 `kernel32` (`CreateFileW`, `ReadFile`, `GetOverlappedResult`, `CreateEventW`, `WaitForMultipleObjects`, `VirtualAlloc`, `VirtualFree`, `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`), and `build.rs` links `kernel32` (`LoadLibraryA`, `SetDllDirectoryA`) and searches `C:\Program Files...`. Although `src/cuda.rs:34-48` contains `#[cfg(unix)]` `dlopen("libcuda.so.1")`, the crate cannot build or run on Linux as checked out.
- **Documentation & benchmark audit:**
  - `HEAD_TO_HEAD_BENCHMARK.md` (`v0.3.0`, `llama.cpp b13363`, repeated-prompt `3x–6x` headline speedups) is **explicitly superseded** by FerrousLLM's own `BENCHMARKS_V2.md` (diverse 6-prompt real text + tuned `llama.cpp b13548` `--moe-cache-mib` + `--moe-cache-cpu-share`). Under `BENCHMARKS_V2.md` (`[UNVERIFIED]` externally — Windows only, `i5-11260H` + 1×16 GiB single-channel DDR4-2667 + RTX 3050 4 GiB):
    - `LFM2.5-8B-Q6_K`: statistical tie on decode (`33.64` vs `31.13–35.30 T/s`).
    - `Qwen3-30B-A3B-Q2_K`: `25.42` vs `20.62 T/s` (`think=OFF`), `29.62` vs `27.25 T/s` (`think=ON`).
    - `Qwen3-30B-Q6_K` (23.37 GiB): `llama.cpp b13548` edged Diverse-6 (`4.79` vs `4.71 T/s`); FerrousLLM preserved more free OS RAM via unbuffered Direct I/O.
    - `Qwen4-35B-UD-Q6_K` (47.45 GiB): `5.23` vs `5.08 T/s` (`--spec none`), cold start `6.04` vs `2.61 T/s`.
  - Artifact check: `benchmarks/raw_logs_v2/` contains `parity/tokenizer_parity_verified.txt`, `quality/{quality_part5a,quality_part5b,qwen4_llama_exact_tpl}.json`, and `speed/{speed_part6a,speed_part6b}.json`; the `benchmarks/raw_logs_v2/tuning/` directory cited in `BENCHMARKS_V2.md:91` is **absent** from the repository snapshot.
- **Qwen4 context cap (`src/qwen4.rs:793`):** `let max_seq = opts.max_ctx.min(2048);` — **no QSA sparse indexer** is implemented; `max_ctx > 2048` is clamped silently (unlike Zwaan, which fails closed and implements full QSA `qsa_kpool` + `2K..32K` allocation/execution).
- **Precision & compiler flags (`build.rs:75,255`, `kernels/common.cuh:27-54`):** Compiles all kernels with `--use_fast_math` and custom inline-PTX `__half` conversions bypassing `<cuda_fp16.h>` to avoid CUDA/MSVC STL version-locks. Targets `sm_75` PTX by default (`build.rs:139`).
- **Resource lifetime & safety risks observed in source:**
  - `src/cuda.rs`: `CudaContext` exposes `free_with` helpers on buffers, but implements no `Drop` calling `cuStreamDestroy_v2` / `cuCtxDestroy_v2` / `cuEventDestroy_v2` (unsafe for repeated context create/destroy).
  - `src/tiered.rs:505-515, 934-947`: silent step-down retries on `VirtualAlloc`/`cuMemAlloc` failures (acceptable for optional cache pools only when explicitly surfaced in telemetry; never silently shrink KV or context).
  - `src/tiered.rs:623`: `score = (freq << 32) | (last_used & 0xFFFF_FFFF)` uses **non-decaying** cumulative `u32` hit counts, forcing `src/qwen4.rs:1722` to special-case prefill hit weighting so prompt templates do not permanently pin Tier-0 slots.
  - Zero `compute-sanitizer` (`memcheck`/`initcheck`/`racecheck`/`synccheck`) results documented in repository.

### 2.2 Per-Mechanism Architectural Analysis

| Mechanism | Source Location (`e0fa06a`) | Algorithm / Bottleneck Addressed | Complexity / HW Assumptions | Correctness Risks & Zwaan Fit | Effort | License |
| --- | --- | --- | --- | --- | --- | --- |
| **Per-expert Tier-0 VRAM hot cache + exclusive VRAM↔RAM swap** | `src/tiered.rs:893-1186` | Fixed `cuMemAlloc` slot pool indexed by `(layer, expert)`. Hysteresis `margin = max(freq >> 2, 2)` and `last_step_used == step_id` in-step pin prevent thrashing. Async D2H demote + H2D promote queued sequentially on `copy_stream`. Fixes whole-layer offload (`-ncmoe`) wasting VRAM on cold experts. | O(num_slots) linear victim scan (tiny for 60–1000 slots; use bucket/heap for >4K). Discrete GPU + pinned staging (`2× slot` H2D + `1× slot` D2H). | High value for Zwaan `NativeMoEStreamer` decode (currently falls back to `CpuExperts`). Replace raw non-decaying LFU with epoch-decayed frequency + explicit budget accounting. | Medium–High (Z5/Z6) | Clean-room design (Apache-2.0 ref) |
| **Split-tier CPU RAM-in-place + GPU VRAM execution** | `src/qwen4.rs:1687-1900`, `DESIGN.md:39-44` | Execute hot VRAM-resident experts on CUDA while executing warm RAM-resident experts **in-place** on CPU AVX-512/AVX2 threads — avoids streaming RAM experts over PCIe when DDR BW > PCIe H2D BW (`38 GB/s` vs `3.1 GB/s` on Zwaan's Gen3 x4 laptop!). | O(active_experts). Crucial whenever `bw_ddr > bw_pcie_h2d` (single/dual-channel laptops). | Already proven architecturally in `llama.cpp` (`--moe-cache-cpu-share`) and Zwaan reference (`ARGUS_HETERO_OVERLAP`). Needs clean native GGML graph support in Zwaan. | High (Z6) | Clean-room |
| **Indirect-control CUDA Graph MoE** | `src/qwen4.rs:485,1339-1375,1768-1799`, `kernels/quant_gemv.cu:2788-3485` | Captures fixed-capacity CUDA Graphs (`max_jobs ∈ {4,8,16}`) reading expert pointers, weights, and `tok_bi` from ping-pong `MappedPinnedBuf` (`MoeIndirectCtrl`), avoiding graph re-capture when active expert IDs change every token. | O(max_jobs) launch overhead; eliminates 3 kernel launches per batch & avoids `cudaErrorGraphExecUpdateFailure (910)` (`#34`). | Requires strict `Release` fence before `cuGraphLaunch` + ping-pong slot ownership (WAR hazard if slot reused before GPU finishes). Ideal candidate for Z6 (`#34`). | High (Z6) | Clean-room / reference |
| **Zero-copy mapped host completion signal & conditional residual add** | `kernels/ops.cu:348-375` (`signal_host_flag`, `vec_add_if_flag`) | `__threadfence_system()` + write to mapped pinned `unsigned int` polled by CPU; skips H2D + add when CPU had 0 jobs. Targets Windows WDDM `cuStreamSynchronize` trap overhead. | Small fixed mapped allocation. Risk: CPU spin loop burns power/cores & can starve CPU MoE worker threads on 4-core i5-11300H. | Benchmark Linux event/sync cost first — Linux CUDA driver overhead is much lower than WDDM. | Low–Medium | Clean-room |
| **P0 boost clock keepalive** | `kernels/ops.cu:326-340`, `src/qwen4.rs:1121-1126,1824-1834` | Calibrates and launches `0.65 ms` FMA loop every `4 ms` to stop Windows WDDM laptops dropping to P8 (405 MHz) during CPU/NVMe stalls. | ~15% GPU duty cycle wasted energy/thermals. | On Linux PowerMizer, measure `nvidia-smi` pstate/clocks during MoE decode before considering. Avoid pointless thermal throttling on laptops. | Low | Clean-room |
| **Shadow-router cross-layer NVMe prefetch + zero-eviction `shadow_scratch`** | `src/qwen4.rs:1096,1390-1487`, `src/tiered.rs:649-723` | Predicts Layer `l+1` cold experts during Layer `l` using a shadow-router; lands prefetches in scratch slots and only commits to live cache on confirmed hit (mispredictions cause zero warm evictions!). Enabled only when `residency < 0.55`. | Helps SSD-spilled models (e.g., 47 GiB Q6 on 16 GiB RAM). Zero win when experts fit in RAM (e.g., Zwaan's 32 GiB RAM host for `Gemma4-26B` 14 GiB and tight `Qwen4-35B` 31.6 GiB). | `shadow_scratch` idea generalizes cleanly to **RAM→VRAM** H2D prefetch too (avoid evicting hot VRAM slots on mispredicted H2D prefetch!). | Medium (Z5/Z6) | Clean-room |
| **Overlapped Direct Unbuffered I/O (`FILE_FLAG_NO_BUFFERING`)** | `src/tiered.rs:101-401,1193-1286` | Bypasses OS page cache to prevent RAM bloat/thrashing when model > RAM; QD=4–8 boosts random NVMe read BW ~1.6× (`1.24→2.08 GB/s`). 4K-aligned slab slots avoid bounce `memcpy`. | Linux equivalent is `O_DIRECT` + `io_uring` / `preadv` (requires aligned offsets/buffers & SATA/NVMe filesystem support — btrfs CoW/zstd caveat on this host!). | **Very relevant** for `model_bytes > avail_ram_bytes` (like `Qwen4-35B` 31.6 GiB on 31 GiB RAM box!). Needs explicit `O_DIRECT` fallback probe on Linux btrfs/compress=zstd. | Medium–High (Z6) | Clean-room |
| **Fused kernels (`qk_norm_rope_kv_update_f16`, `gqa_attention_f16`, `rms_norm_and_q8_1`, `swiglu_and_q8_1`)** | `kernels/{attention.cu,ops.cu,quant_gemv.cu}` | Collapses 4–5 small elementwise/norm/RoPE/quantize kernels into 1 launch. | Requires custom CUDA PTX outside `libggml`; `--use_fast_math` risks numerical drift. | Zwaan keeps `libggml` as its single compute substrate (zero duplicate runtime). Evaluate upstreaming/targeted fusion in Z6 only if profiling shows launch-bound decode. | High (Z6) | Reject wholesale fork |
| **Built-in MTP & DFlash2 speculative decoding** | `src/spec.rs`, `src/dflash2.rs`, `src/qwen4.rs:649-651,979-1061` | Draft/verify loop + `blk.40` MTP head + `0.08 ms` KV-only catchup graph. `BENCHMARKS_V2.md` honestly reports MTP shrinks 4 GB VRAM expert slots (`91→60`), hurting short prose slightly while helping structured code (`+25%` suite wall time). | Needs extra VRAM/RAM for draft head + rollback safety on hybrid recurrent state (`GDN`/conv). | Track in Z9 (`#44`); already matches Zwaan's prior finding that MTP slows 128-exp DDR4 MoE without sufficient VRAM headroom. | High (Z9) | Clean-room concept |
| **GGUF `BTreeMap` deterministic routing & `.round_ties_even()`** | `src/qwen4.rs:1655`, `src/quant.rs` (cited in `BENCHMARKS_V2.md:40-41`) | Deterministic reduction order eliminates `HashMap` `RandomState` logit drift across runs. | O(K log K) for tiny K (<=16). | Zwaan's C++ graph already uses deterministic GGML ordering. Good invariant to enforce in any new expert cache / scheduler! | Trivial | Standard engineering |

---

## 3. Competitive Decision Matrix (`B2`)

| Candidate Technique | Reference | Classification | Rationale & Zwaan Target |
| --- | --- | --- | --- |
| Per-expert VRAM hot-cache + exclusive swap-promotion with hysteresis & in-step pin | FerrousLLM (`tiered.rs`), `llama.cpp` (`--moe-cache-mib`, PR `#35485`/`#35306`) | **ADAPT TO ZWAAN** | Highest single lever for 26B–35B MoE decode on 4 GB VRAM laptops; use **decayed frequency** (not unbounded `u32`) + Zwaan's checked resource accounting & explicit cancellation. |
| Split-tier VRAM-hot + CPU-RAM-in-place MoE execution | FerrousLLM (`qwen4.rs`), `llama.cpp` (`--moe-cache-cpu-share`), vLLM EPLB RFC | **ADAPT TO ZWAAN** | Critical physics match: on PCIe Gen3 x4 (`~3.1 GB/s`) + dual-channel DDR4 (`~38 GB/s`), executing RAM-resident cold experts in-place on CPU beats PCIe H2D streaming by `~10×` for batch=1! |
| Zero-eviction prefetch scratch slots (`shadow_scratch`) | FerrousLLM (`tiered.rs:649-723`) | **ADOPT CONCEPT** | Cleanly protects hot VRAM/RAM cache lines from speculative prefetch mispredictions. |
| Multi-threaded L3-exceeding DDR + PCIe H2D/D2H bandwidth probing | Project Zero (`bw_probe.c`), FerrousLLM (`DESIGN.md:23-36`) | **ADAPT TO ZWAAN** | Replaces single-threaded 64 MiB `measure_ddr_bandwidth_gbs()` (`19.9 GB/s` under-measurement on i5-11300H) inside Z5 Adaptive Execution Planner (`#29`). |
| Indirect-control CUDA Graph MoE dispatch | FerrousLLM (`qwen4.rs:1339-1375`, `quant_gemv.cu`) | **BENCHMARK FIRST** | Directly addresses `#34` (`cudaErrorGraphExecUpdateFailure 910`); prototype in Z6 after Z5 expert cache lands and graph-capture overhead is measured on Linux. |
| Overlapped Direct I/O (`O_DIRECT` + `io_uring`/async) for `model > RAM` | FerrousLLM (`tiered.rs:101-401`) | **BENCHMARK FIRST** | Important when `Qwen4-35B` (`31.6 GiB`) exceeds free RAM; verify Linux `btrfs compress=zstd` alignment/behavior on this host before committing. |
| Pinned host staging pool reuse & double-buffering | Zwaan `NativeMoEStreamer` / `argus_cache` P3 | **ALREADY IMPLEMENTED** | Already implemented for layer-major prefill (`ring_slots=2`, per-slot `host_stage_buf`). Needs elimination of CPU `memcpy` bounce & per-layer graph rebuild overhead. |
| Decayed-frequency LRU + `admit_margin` + calibrated cost model | Basalt (`709fb5c`), `llama.cpp` PR `#35306` (Decayed-CRF) | **ADOPT CONCEPT** | Fixes non-decaying LFU prompt-template poisoning (`ferrous-llm` `tiered.rs:623`). |
| Mapped-pinned spin-sync (`signal_host_flag`) | FerrousLLM (`ops.cu:348-356`) | **BENCHMARK FIRST** | Built primarily for WDDM `cuStreamSynchronize` trap latency; test whether Linux CUDA event wait overhead actually warrants burning a CPU core on 4-core laptops. |
| P0 boost-clock keepalive kernel (`gpu_p0_keepalive`) | FerrousLLM (`ops.cu:326-340`) | **BENCHMARK FIRST** | Measure Linux PowerMizer pstate behavior during sparse MoE decode first (`nvidia-smi` telemetry in Phase C). Reject if GPU stays P0 or thermal throttling hurts sustained speed. |
| Custom from-scratch CUDA PTX runtime replacing `libggml` | FerrousLLM (`kernels/*.cu`) | **REJECT** | Violates Zwaan's single-substrate GGML invariant, introduces `--use_fast_math` drift, drops SM/ROCm/Vulkan/Metal portability, and lacks `compute-sanitizer` hygiene. |
| Built-in MTP / DFlash2 speculative decoding on 4 GB VRAM | FerrousLLM (`spec.rs`, `dflash2.rs`) | **BENCHMARK FIRST** | Defer to Z9 (`#44`). Re-measure only after Z5/Z6 hot-expert caching stabilizes — `BENCHMARKS_V2.md` confirms MTP steals precious 4 GB VRAM expert slots (`91→60`) on prose. |
| Non-decaying LFU hit counts + silent `VirtualAlloc`/`cuMemAlloc` step-down | FerrousLLM (`tiered.rs:505,623,934`) | **REJECT** | Unbounded counts poison cache with prefill tokens; silent shrinking violates Zwaan's explicit, explainable resource-budget contract. |
| Silent `max_ctx.min(2048)` clamping (no QSA indexer) | FerrousLLM (`qwen4.rs:793`) | **REJECT** | Violates Zwaan's strict no-silent-context-truncation invariant. |
| Hierarchical KV L1/L2/L3 (HiCache) & PagedAttention wrappers | SGLang (`31290385`), FlashInfer (`7bfe2eb0`) | **ADOPT CONCEPT** | Zwaan already implements opt-in `PagedKvCache` with GPU↔Host migration (`Z2`); true block-table paged attention & automatic prefix caching belong to `#30` (post-Z5). |
| Win32 `CreateFileW` / `VirtualAlloc` / `nvcuda.dll` direct bindings | FerrousLLM (`tiered.rs`, `build.rs`) | **NOT APPLICABLE** | Windows-specific implementation; Zwaan keeps portable POSIX/Win32 OS abstraction in `zwaan_platform.h` + `libggml` backends. |
| FerrousLLM V2 benchmark numbers (`BENCHMARKS_V2.md`) | FerrousLLM | **UNVERIFIED** | Not independently reproducible on Linux (`NOT_TESTED`); `raw_logs_v2/tuning/` absent from repo. Treat solely as directional hypotheses. |

---

## 4. Matched Competitive Benchmark Specification (`B3`)

| Engine | Linux `x86_64` Status | Notes |
| --- | --- | --- |
| **Zwaan Native** (`libzwaan_native_engine.so`, `sprint/z5-adaptive-execution`) | **TESTED** (Phase C) | Zero `libllama`, isolated `libggml` `1579b02` |
| **Zwaan Reference / `llama.cpp` `1579b02`** (`scratch/llama.cpp-v240/build-cuda/bin/llama-server`) | **TESTED** (Phase C where applicable) | Pinned `1579b02`, exact same GGUF files |
| **Upstream `llama.cpp` `de66854` (`--moe-cache-mib`)** | **NOT_TESTED** (not compiled locally in Z5 baseline; `1579b02` baseline already includes `moe_cache_size` / `moe_cache_cpu_share`) | Can be tested against exact same GGUF SHA256s in dedicated follow-up |
| **FerrousLLM `e0fa06ac`** | **`NOT_TESTED`** | Windows-only (`src/tiered.rs` Win32 `CreateFileW`/`VirtualAlloc` + `build.rs` `kernel32.dll`). Do not invent Linux support or delay Linux Z5 engineering. |

### Reproducible Matched Protocol (for Linux & Future Windows Side-by-Side Runs)
1. **Exact GGUF SHA256** verified and logged per model (never compare different quantizations, e.g. `Q4_K_M` vs `UD-Q6_K`).
2. **Exact prompt token IDs** (serialized integer ID array, zero template/BOS discrepancy).
3. **Matched parameters:** identical `n_ctx`, KV dtype (`F16` default; `Q8_0` separate arm; `Q4_0` experimental separate arm), `max_new_tokens`, `temperature=0.0`, `repeat_penalty=1.0`, fixed `seed`, `n_batch`/`n_ubatch`, `n_threads`, GPU offload config (`ngl`, `n_cpu_moe`, cache MiB).
4. **Environment disclosure:** exact power state (AC), GPU clock/pstate/temp (`nvidia-smi`), RAM available, swap used, cold (dropped page cache) vs. warm (RAM-resident) explicitly separated.
5. **Separated metrics:** Load time, TTFT, prefill `tok/s`, decode `tok/s` (overall & steady tokens `6+`), ITL `p50/p95/p99`, peak VRAM/RSS, H2D bytes & BW, greedy token parity.
6. **Trials:** Minimum 3 alternating trials per arm (6+ recommended for noisy runs).
