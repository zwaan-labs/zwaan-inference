# Zwaan Inference Architecture

> **Historical transition reference:** For the current, source-verified Zwaan Inference architecture (`v0.1.1-alpha.1`, unmodified GGML `1579b02`, `libzwaan_native_ext`, `ExpertCache`, speculative decoding, and ZAEF GLM boundaries), see **[`docs/architecture/README.md`](architecture/README.md)**. The notes below are preserved unchanged for existing anchors and pre-Zwaan ARGUS/reference-adapter history.

Zwaan Inference is a pure, general-purpose, hardware-adaptive **inference runtime** for Dense, Sparse MoE, Hybrid Attention+SSM/Recurrent, Pure SSM, Multimodal, and Embedding models, built from cleanly separated layers:
- **Rust Control Plane & OpenAI Gateway (`rust/` → `zwaand` + `zwaan`):** zero-Python runtime daemon with OS `flock` singleton guard (`zwaand.lock`), systemd integration (`zwaand.service`), composable `ModelCapabilities` GGUF inspector, universal hardware discovery (`hw_discovery`: CPU P/E/NUMA/caches/ISA, multi-vendor PCIe root-port-clamped GPU topology, NVML with cached handle leak-protection, RAM/swap/PSI), 5-regime universal `PlacementPlan` (`R0..R4`: `FullGpu` / `PartialGpu` / `CpuOnly` / `HeteroMoe` / `UnknownUpstreamFit`), opt-in `--num-ctx auto` / `--kv-cache-type auto` + pre-launch `memory_fit_preflight` refusal, Dense Partial-GPU VRAM opportunity-cost policy (`dense.rs`), `CalibrationStore` + `zwaan tune` auto-tuner, architecture-gated OpenAI `/v1/*` gateway, embedded WebUI, and multi-arch `zwaan bench` / `zwaan doctor` / `zwaan profile` / `zwaan replay`.
- **Native Zero-`libllama` Engine (`engine/` → `libzwaan_native_{core,runtime,engine}.so`):** C++17 native runtime built directly over isolated `libggml` (`engine/cmake/ggml_substrate`) with GGUF parser/validator, `ZwaanBufferPool`, `ResidencyController`, contiguous KV cache, byte-level BPE tokenizer, and native Qwen2 graph execution behind the backend-free C99 ABI (`include/zwaan_engine.h`).
- **Temporary Reference Adapter (`argus_cache/csrc/` + `integrations/llama.cpp/argus.patch` → `libzwaan_engine.so`):** optional transition backend against pinned `llama.cpp` revision `1579b02`, providing P3 double-buffered layer-major MoE prefill, Parallel Heterogeneous Exact Attention (HEA), adaptive HEA cost modeling, Dynamic RAM Watchdog, native C++ single-pass VoC routing, and differential correctness validation until native G4/G5 parity is complete.
- **Thin Python SDK (`zwaan/`):** pure-stdlib, zero-dependency HTTP/SSE client (`ZwaanClient`) and C99 ABI `ctypes` wrapper (`NativeEngine`).

Its optimization scope spans four axes on consumer GPU/RAM hardware (verified on RTX 3050 Ti 4 GB + i5-11300H + 32 GB DDR4, with hardware-agnostic abstractions for larger GPUs):
1. **Compute:** runtime per-request `moe_top_k`, per-layer `moe_top_k_layers`, `CPU_REPACK` AVX-512/AVX2 `Q4_0_8x8` & eligible `Q4_K` MoE decode, and native C++ VoC reasoning-budget routing.
2. **Memory:** adaptive VRAM & RAM budget planner (`balanced`/`decode`/`prefill`/`coexist`), elastic host MoE RAM pinning (`Dynamic RAM Watchdog`), non-active GGUF page reclaim, and exact `K1`/`S1`/`C1` tiered quantized KV caches with GPU-resident Hadamard rotation (`k_rot`/`v_rot` on `CUDA0`).
3. **Bandwidth:** double-buffered async `P3` DMA layer-major MoE prefill (`ARGUS_P3_BUFFERS=auto|1|2`, `ARGUS_P3_COALESCE=1` default ON, separate `CPU_REPACK` vs `mmap` crossover policies, fingerprint-keyed calibration store in `~/.argus_runtime/p3_profiles.json`), cooperative Copy-Engine yielding, bit-exact `Q4_0_8x8` streaming un-repack, `ARGUS_HETERO_OVERLAP`, watermarked `argus_kv_mirrors_attach()`, and opt-in Level-1/Level-2 decode roofline profiling (`ARGUS_DECODE_PROFILE=1|2`).
4. **Capability & Operations:** OpenAI-compatible `/v1/*` API (`docs/openai-compatibility.md`), GGUF-verified multi-LoRA specialist cassette hot-swap with per-request isolation and KV invalidation, bounded queue backpressure, crash rollback, and zero-Python native benchmarking/profiling.

---

## System Map

```text
rust/ (zwaan CLI + zwaand daemon — ZERO Python runtime dependency)
  |
  +-- zwaan-core (shared library):
  |   - config.rs: typed ZwaanConfig, schema validation, CLI > ZWAAN_* > ARGUS_* > config.json > Default precedence, atomic save.
  |   - engine/: safe RAII Rust bindings over include/zwaan_engine.h (Send + !Sync).
  |   - gguf.rs + npz.rs: hardened GGUF v2/v3 layout/tensor/quant parser and NPZ VoC archive reader.
  |   - telemetry.rs: D3cold-safe sysfs GPU discovery, dynamic libnvidia-ml loading, /proc/meminfo & SIMD probe.
  |   - vram_planner.rs + p3_profiles.rs: P1 adaptive VRAM/RAM planner + fingerprint-keyed P3 K-crossover store.
  |   - lora.rs + model_registry.rs: GGUF-verified multi-LoRA planner + model-agnostic mmproj family matcher.
  |   - command.rs: deterministic llama-server reference argv & transition env planner.
  |
  +-- zwaand (Axum HTTP/SSE gateway + process supervisor + in-process host):
  |   - openai.rs + openai_validate.rs: /v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings
  |     (SSE streaming, include_usage, tools, tool_choice, response_format, stop, seed, strict 400 on unknown params).
  |   - api.rs + chat_proxy.rs + cache.rs: /api/* management & chat endpoints, (path, len, mtime) GGUF cache,
  |     TTL + invalidation-backed LoRA registry cache, /api/profile & POST /api/profile/reset.
  |   - supervisor.rs: managed llama-server lifecycle, ephemeral 0600 backend.key (--api-key-file) preventing
  |     direct bypass of Rust admission control, rollback on failed model switch, crash backoff.
  |   - inprocess.rs + inprocess_http.rs: direct C ABI execution inside zwaand without subprocess spawning.
  |
  +-- zwaan-cli (`zwaan` native CLI):
      - start [--wait --wait-timeout] (with config rollback on startup failure), stop, restart, status, ps, logs.
      - plan, inspect, list, doctor, chat, version.
      - profile.rs (`zwaan profile`): Level-1/2 roofline & expert telemetry reader/resetter.
      - bench.rs (`zwaan bench`): reproducible TTFT/prefill/decode benchmark + P3 crossover sweep + profile saver.
      - replay.rs + replay_trace.rs (`zwaan replay`): ARGETRC v1 binary trace parser, distribution/Markov/cache replay.

llama.cpp (1579b02) + integrations/llama.cpp/argus.patch + argus_cache/csrc/ (libargus)
  |
  +-- [1. Memory & Desktop Coexistence]
  |   - argus_dynamic_ram.cpp: GGUF page reclaim, priority pinning, 512 MiB hysteresis watchdog under ARGUS_AUTO=1.
  |   - argus_telemetry.h + argus_decode_profile.h + argus_expert_stats.h:
  |     * Lock-free counters exported via GET /props ["argus"], GET /argus/expert-stats, POST /argus/reset.
  |     * Default-OFF Level-1/2 decode profiler (cpu_split, mmid/barrier, d2h_sync, last_gpu_split, lm_head,
  |       logits_d2h, sample_ms, gpu_active/idle, event_ring_overflows) and opt-in binary ARGETRC v1 expert trace.
  |
  +-- [2. Prefill Plane]
  |   - ggml_layer_prefill.{h,cpp} + ggml_cuda_external.cu (P3 Double-Buffered Async DMA):
  |     * Default-ON coalescing (`ARGUS_P3_COALESCE=1`), separate CPU_REPACK vs mmap crossover thresholds,
  |       per-K threshold map (`ARGUS_P3_MIN_TOKENS_BY_K`), phase-shared VRAM arena + on-demand slot 1.
  |     * Dedicated low-priority non-blocking dma_stream + 2x2 MiB pinned bounce ring + streaming Q4_0_8x8 un-repack.
  |   - ggml_kv_tiers.cpp: watermarked argus_kv_mirrors_attach() copying only populated [0, active_cells).
  |
  +-- [3. Decode, Parallel HEA & Adaptive Compute Plane]
      - ggml_decode_attention.cpp (K1) + ggml_split_attention.cu (S1/C1 + merge_two_partials) + argus_hea_planner.h:
        * Parallel Heterogeneous Exact Attention (HEA): when KV overflows GPU mirror (`mirror_cells < n_kv`),
          CPU K1 partials run concurrently with GPU S1 partials pre-launched via `ggml_backend_sched`
          `hetero_overlap`, merged directly in VRAM via numerically stable FP32 log-sum-exp (`ARGUS_HEA_PARALLEL=1|0`).
        * Adaptive HEA Cost Model (`argus_hea_planner.h`): selects `gpu_only` (zero spill when KV fits),
          `parallel_hea`, `serial_s1`, or `cpu_k1` from effective GPU/CPU bandwidth & sync/merge costs,
          refined online via EMA from CUDA event timings.
      - llama-memory-hybrid-idx.cpp: budget-gated GPU placement of Qwen4 QSA Indexer (`mem_idx`) under `-nkvo`
        (`ARGUS_IDX_GPU_OPT=0` preserves explicit CPU fallback), eliminating 164–328 MiB/tok PCIe H2D copies.
      - Heterogeneous Overlap (`gemma4`, `qwen35moe`): async GPU shared MLP/expert overlapped with CPU routed MoE.
      - Native C++ Single-Pass VoC (`argus_voc.h` + `server-context.cpp`): 1-HTTP `preserve_kv` probe, end-1 SWA
        checkpoint, strict `(prompt_moe_top_k, prompt_moe_top_k_layers)` KV reuse guard.
      - `ARGUS_CUDA_GRAPH_EXT`: remains default OFF (verified regression on 4 GB single-stream hetero decode).

zwaan/ (Native Python SDK & C99 ABI ctypes wrapper, zero third-party deps)
  - zwaan/client.py: stdlib-only `ZwaanClient` HTTP/SSE client for `zwaand`.
  - zwaan/native.py: stdlib-only `NativeEngine` (`ctypes`) bindings to `libzwaan_native_engine.so`.

argus_cache/csrc/ (Temporary llama.cpp Reference Adapter C++/CUDA Sources)
  - Retained strictly for pinned `integrations/llama.cpp/argus.patch` builds (`-DARGUS_CORE_DIR=argus_cache/csrc`); native `engine/` builds have zero compile or include dependency on `argus_cache/csrc/`.
```

---

## Design Invariants

1. **Exactness first:** `K1`/`S1`/`C1`, `P3`, `ARGUS_P3_COALESCE`, and `ARGUS_HETERO_OVERLAP` never approximate attention or logits; every path is tested against `float64` references and greedy/logprob parity.
2. **Zero-Python runtime:** `zwaand`, `zwaan`, `zwaan bench`, `zwaan profile`, and `zwaan replay` have zero Python runtime dependencies (verified in a sanitized zero-Python `PATH` smoke test; not yet validated on a fresh OS image with no system Python installed).
3. **Zero silent drops & strict boundaries:** Scoped OpenAI `/v1/*` compatibility (`docs/openai-compatibility.md`) rejects unsupported parameters with HTTP 400 (`unsupported_parameter`), direct `llama-server` access is blocked via ephemeral `0600` `backend.key`, and uncalibrated installs fall back cleanly (`CPU_REPACK` `512`, `mmap` `256`) without hardcoded laptop thresholds.
4. **Opt-in diagnostics:** `ARGUS_DECODE_PROFILE`, `ARGUS_EXPERT_STATS`, and `ARGUS_EXPERT_TRACE` default to OFF with single relaxed-atomic guards and `POST`-only reset semantics.
