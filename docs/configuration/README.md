# Configuration

Canonical entry point for Zwaan Inference runtime configuration, precedence rules, and experimental opt-in flags.

## Precedence Order

Control-plane settings resolve from highest to lowest priority:

1. Explicit CLI flags (`zwaan start ...`, `zwaan plan ...`, `zwaan chat ...`)
2. Environment variables (`ZWAAN_*`; canonical `env.rs` parsing)
3. Config file under `ZWAAN_RUNTIME_DIR` or `~/.config/zwaan` (reuses `~/.argus_runtime` automatically if the new directory does not exist)
4. Built-in safe defaults

## Default-OFF Safety Rule

Experimental, hardware-sensitive, or lossy execution paths are **disabled by default** and require explicit opt-in:

- **GLM Tier-B/C elastic memory (ZAEF):** OFF (`enable_glm_elastic=true` or `ZWAAN_GLM_ELASTIC=1`)
- **Adaptive speculative decoding:** OFF by default; opt-in via the optional C extension ABI in [`include/zwaan_spec.h`](../../include/zwaan_spec.h) (`ZWAAN_SPEC_MODE_AUTO` or `ZWAAN_SPEC_MODE_FORCE`)
- **MoE `ExpertCache`:** OFF by default; enable via `ZWAAN_EXPERT_CACHE_MODE=lfu|static` (optionally bounded with `ZWAAN_EXPERT_CACHE_SLOTS`)
- **CPU repack:** `ZWAAN_CPU_REPACK` OFF (`1`/`ggml` or `native`/`zwaan`/`2` opt-in)
- **`Q4_0` KV cache:** experimental opt-in only (`f16` is the default KV dtype; `q8_0` is policy-gated for `hd <= 256` with FlashAttention ON)
- **Optional `io_uring` Engram/PLE ring:** `ZWAAN_ENABLE_IO_URING` OFF (`pread` fallback)
- **Consumer-aware PLE continuity (`ZWAAN_PLE_CONT`):** OFF

## Knob Categories

- **Backend & device selection:** `ZWAAN_ENGINE_MODE`, `ZWAAN_ENGINE_BACKEND`, `ZWAAN_DEVICE_MODE`, `ZWAAN_DEVICE_BACKEND`, `ZWAAN_DEVICE_PCI_BUS_ID`, `ZWAAN_NATIVE_ENGINE_LIB`, `ZWAAN_DISABLE_METAL`
- **Memory & KV sizing:** `ZWAAN_NUM_CTX`, `ZWAAN_KV_CACHE_TYPE`, `ZWAAN_MIXED_KV_DTYPE`, `ZWAAN_N_GPU_LAYERS`, `ZWAAN_UBATCH_SIZE`, `ZWAAN_LAZY_MODE`, `ZWAAN_GLM_ELASTIC` *(experimental opt-in)*
- **CPU & MoE execution:** `ZWAAN_CPU_TP_POLL`, `ZWAAN_PIN_P_CORES`, `ZWAAN_CPU_REPACK`, `ZWAAN_EXPERT_CACHE_MODE`, `ZWAAN_EXPERT_CACHE_SLOTS`, `ZWAAN_P3_CHUNK_MIB`, `ZWAAN_P3_COALESCE`, `ZWAAN_P3_UNREPACK_THREADS`, `ZWAAN_PLE_STORAGE`
- **In-process scheduler & paged KV:** `ZWAAN_INPROCESS_PAGED_KV`, `ZWAAN_INPROCESS_PAGED_BLOCK_SIZE`, `ZWAAN_INPROCESS_MAX_ACTIVE_SEQS`, `ZWAAN_INPROCESS_MAX_BATCH_TOKENS`, `ZWAAN_INPROCESS_PREFILL_CHUNK_SIZE`, `ZWAAN_INPROCESS_MIXED_BATCH`
- **Security & networking:** `ZWAAN_ALLOW_REMOTE`, `ZWAAN_API_TOKEN`, `ZWAAN_RUNTIME_DIR`
- **Diagnostics & tracing:** `ZWAAN_ROUTING_TRACE`, `ZWAAN_ROUTING_RING_CAP`, `ZWAAN_PHASE_TIMERS`, `ZWAAN_KV_ROT_DISABLE`

## Full References

- [Config & Troubleshooting Guide](../guides/config-and-troubleshooting.md) — Complete environment variable table and diagnostic workflows
- [Memory Planning & Admission](../architecture/memory-planning.md) — Dynamic VRAM/RAM/PSI/cgroup budgets and refusal behavior
- [Auto Memory Config Experiment](../auto-memory-config-experiment.md) — Reproducing `--num-ctx auto` and `--kv-cache-type auto` without a GPU
- [Troubleshooting](../getting-started/troubleshooting.md) — Common runtime and loader errors
- [Source Definition (`rust/crates/zwaan-core/src/config/`)](../../rust/crates/zwaan-core/src/config/) — Authoritative Rust config and env parser
