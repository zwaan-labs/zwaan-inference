# Configuration Reference, Diagnostics & Troubleshooting (Z10-B.7 Items #13, #14)

> **Source baseline:** `0f5fc9d` (`0.1.0-beta.5` line; `0` GGML patches post-`f43162f`).  
> Default safety rule: experimental/opt-in flags (`Q4_0` KV, `ZWAAN_CPU_REPACK`, `ZWAAN_PLE_CONT`, `ZWAAN_ENABLE_IO_URING`, `ZWAAN_SPEC_MODE_AUTO`, `meta_controller_enabled`, `shadow_scratch_slots`) stay **OFF by default**.

---

## 1. Key Environment Variables & Runtime Configuration (#13)

| Variable | Default | Purpose / Safety Contract |
| --- | --- | --- |
| `ZWAAN_ENGINE_MODE` | `inprocess` | `inprocess` (direct C ABI, default) or `subprocess` (explicit legacy `llama-server`). |
| `ZWAAN_ENGINE_BACKEND` | `native` | `native` (`libzwaan_native_engine`, zero `libllama`) or `reference` (explicit legacy adapter; no silent fallback). |
| `ZWAAN_DEVICE_MODE` | `auto` | Rust control-plane target mode (`auto`, `gpu`, `cpu`, `cuda`, `rocm`, `vulkan`). |
| `ZWAAN_DEVICE_BACKEND` | `auto` | C++ native engine backend filter (`auto`, `cpu`, `any_gpu`, `cuda`, `vulkan`, `rocm`, `metal`). |
| `ZWAAN_DEVICE_PCI_BUS_ID` / `ZWAAN_BACKEND_DIR` / `ZWAAN_NATIVE_ENGINE_LIB` | unset | Pin canonical PCI bus ID, override backend plugin dir, or override native shared library path. |
| `ZWAAN_RUNTIME_DIR` | XDG / `~/.config/zwaan` | Runtime/config dir override (reuses legacy `~/.argus_runtime` automatically if new dir does not exist). |
| `ZWAAN_KV_CACHE_TYPE` | `f16` | `f16` default (`#68`); `q8_0` policy-gated (`balanced_kv`/`fast_k`, `hd<=256`); **`q4_0` `EXPERIMENTAL` off-default** (`PPL 774.173` on `qwen2.5-0.5b` SM86!). |
| `ZWAAN_NUM_CTX` | `auto` | Explicit token count (`>=4096` on `zwaand` switch API, else HTTP `400`) or memory-budgeted auto sizing. |
| `ZWAAN_N_GPU_LAYERS` | `auto` | Layer offload count (`0` = CPU-only). |
| `ZWAAN_UBATCH_SIZE` | `512` | Micro-batch size (logits workspace still allocates `n_outputs=1` dynamically when single-output). |
| `ZWAAN_API_TOKEN` | unset | Optional bearer token required for remote binding (`--allow-remote`). |
| `ZWAAN_ALLOW_REMOTE` | `0` | Loopback-only unless explicitly enabled with auth token. |
| `ZWAAN_CPU_TP_POLL` | `5` (adaptive `10u` flat non-SMT) | Persistent CPU thread-pool spin poll count (`0..100`, `Z10B-04`). |
| `ZWAAN_PIN_P_CORES` | on where hybrid detected | Persist `workers[0]` P-core affinity on hybrid CPUs (`Z10B-04`). |
| `ZWAAN_CPU_REPACK` | **OFF** | Opt-in repack: `1`/`ggml` (GGML extra-buffer repack; `Q4_0`/`Q4_K` only, `Q2_K` disabled) or `native`/`zwaan`/`2` (Zwaan `ZwaanBlockQ4_0x8`, experimental D-04). High cold/swap risk on 31 GiB hosts; see `D-04`/`Z10B-40`. |
| `ZWAAN_PLE_STORAGE` | **OFF** | Storage-backed PLE table (`Gemma-4`/`Qwen4`). |
| `ZWAAN_PLE_CONT` | **OFF** (`0`/unset) | `1` = force, `auto` = consumer-aware gate (`Z10B-22`, kept OFF until thermal-safe live A/B passes). |
| `ZWAAN_PLE_O_DIRECT` / `ZWAAN_PLE_CACHE_MIB` | platform default | Direct I/O & cache cap for storage-backed PLE. |
| `ZWAAN_SCHED_OP_OFFLOAD` | auto | Override scheduler op offload (`0` = force host). |
| `ZWAAN_MIXED_KV_DTYPE` | auto | Reconciled in `runner.cpp:263` (`Z10B-09`); protects `hd=512` layers under GPU+FA. |
| `ZWAAN_KV_ROT_DISABLE` | `0` | Disables Walsh-Hadamard KV rotation (debug/validation only). |
| `ZWAAN_NATIVE_GPU_ARGMAX` | `1` | GPU-side greedy argmax + lazy logits transfer. |
| `ZWAAN_RECR_D2D_BACKUP` | auto | GPU D2D recurrent shadow backups for hybrid models (`qwen35`/`qwen4exp`). |
| `ZWAAN_P3_CHUNK_MIB` / `ZWAAN_P3_COALESCE` / `ZWAAN_P3_UNREPACK_THREADS` | auto | Layer-major P3 MoE prefill controls. |
| `ZWAAN_INPROCESS_PAGED_KV` / `ZWAAN_INPROCESS_PAGED_BLOCK_SIZE` / `ZWAAN_INPROCESS_MAX_ACTIVE_SEQS` / `ZWAAN_INPROCESS_MAX_BATCH_TOKENS` / `ZWAAN_INPROCESS_PREFILL_CHUNK_SIZE` / `ZWAAN_INPROCESS_MIXED_BATCH` | contiguous / safe defaults | Opt-in in-process scheduler & paged KV tuning (`rust/crates/zwaan-core/src/config/env.rs`). |
| `ZWAAN_QUALITY_MODE` / `ZWAAN_TUNING_MODE` / `ZWAAN_LAZY_MODE` / `ZWAAN_CPU_AFFINITY` / `ZWAAN_NUMA_POLICY` | `exact` / `safe` / auto | Control-plane quality boundary, tuning depth, lazy PLE loading, and affinity/NUMA hints (`env.rs`). |
| `ZWAAN_HYBRID_SPLIT` / `ZWAAN_ROUTING_TRACE` / `ZWAAN_ROUTING_RING_CAP` / `ZWAAN_PHASE_TIMERS` | auto / OFF | Native C++ hybrid-split override, expert routing ring trace, and phase timers (`zwaan_qwen2_create.cpp`). |
| `ZWAAN_DISABLE_METAL` | `0` | Force CPU-only on macOS even when Metal compiles. |
| `ZWAAN_ENABLE_IO_URING` | **OFF** | Optional runtime probe for Engram/PLE async IO ring (`6b9ba72`, zero `liburing` link dep; falls back cleanly to `pread`). |
| `ZWAAN_SPEC_MODE_OFF` *(C API default)* | `OFF` (`0`) | Adaptive Speculative decoding (`include/zwaan_spec.h`) defaults OFF (zero overhead); `AUTO` (`1`) / `FORCE` are opt-in only (see SM75 Phase 2 caveats in `docs/guides/matrices-and-limitations.md`). |
| `ZWAAN_ENABLE_TEST_HOOKS` | **OFF** (build flag) | Keeps test corruption symbols (e.g. `corrupt_seq_byte_for_test`) absent from production `.so`s (`Z10B-08`). |

*Control-plane default-OFF levers (`Z10-B.2`):* `lfu_fair_layer_rr=true` (fair-RR promotion window; rollback `false`), `meta_controller_enabled=false` (`D-02` Meta-Adaptive Controller), `shadow_scratch_slots=0` (`Z10B-32`). Legacy naive dynamic LRU remains **`NO-GO`**.

*Canonical `Z10B-05` / `D-11` safety thresholds (1:1 Rust `controller.rs` + C++ `zwaan_admission.h`):* PSI elevated `15/10` (`some`), `5/3` (`full`); PSI critical `35/15` (`some`), `15/5` (`full`); reserve elevated enter/exit `1.25x` / `1.50x`, critical exit `1.25x`; `DEFAULT_RECLAIM_TIMEOUT_MS=5000`, `HIGH_FRAGMENTATION_THRESHOLD=0.35`, `DEFAULT_DEFER_BASE_MS=250`, `DEFAULT_DEFER_CRITICAL_MS=1000`.

---

## 2. Diagnostics & Troubleshooting (#14)

| Symptom | Root Cause / Check | Resolution |
| --- | --- | --- |
| **`zwaan start` or `load_model` rejects memory admission** | `ram_reserve` / `vram_reserve_mib` exceeds available headroom (`Z77-02`, `D-11`). | Run `zwaan plan --model <path> --adaptive --json` to inspect `immediate` vs `post_reclaim_expected` budgets; reduce `--num-ctx`, lower `--ngl`, or adjust reserve. |
| **Windows CUDA plugin fails to load (`*_13.dll` mismatch)** | Side-by-side CUDA 12.8 vs 13.x runtime DLLs (`#69`, `Z10B-12`). | Run `zwaan doctor` — B.1 detects `*_13.dll` under `bin\x64` and prints exact CUDA 12.8 / driver guidance. Ensure `vc_redist.x64.exe` and matching CUDA 12.8 runtime DLLs are installed. |
| **Optimus / hybrid laptop picks iGPU instead of dGPU** | Prior `gpus.first()` bug fixed in Z10-B.1 (`Z10B-07`) via `select_gpu(None, None)`. | Confirm target device in `zwaan doctor --json`; pass `--device cuda` if forcing dGPU (avoid waking `D3cold` unless `--allow-wake`). |
| **`Z77-FAOFF-01`: silent FlashAttention disable warning** | Non-FA masked holes caused `max_abs=0.4457` drift in Z7 paged prefix reuse (`Z10B-16`). | Keep FlashAttention ON for paged prefix reuse; B.1 refuses silent Auto `FA->Std` fallback and warns on explicit Std. |
| **HTTP `400` on `/v1/chat/completions` or `/api/models/switch`** | Intentional fail-closed validation (`Z10B-31` unsupported OpenAI fields like `tools`/`logprobs`/`logit_bias`; `Z10B-13` `num_ctx < 4096`). | Remove unsupported parameters or pass `num_ctx >= 4096` (or `auto`). |
| **Benchmark run exits `THERMAL_ABORTED` (`CPU >= 95°C` or `GPU >= 90°C`)** | Host thermal protection under `no_turbo=0 @ 4.4 GHz` (`PL1=60W/PL2=64W`). | Wait for `CPU <= 65°C` / `GPU < 75°C` cooldown; never weaken abort thresholds. Inspect sustained clocks and `thermal_throttle` deltas in telemetry JSON. |
| **Poor output quality / `PPL` collapse with `Q4_0` KV** | Known `EXPERIMENTAL` defect (`qwen2.5-q4_k_m` SM86 `FA=1` `Q4_0` KV `PPL 774.173`, `KL=3.7120`, `Top-1=1/9`). | Switch back to default `f16` KV (or policy-gated `q8_0` KV where `hd <= 256`). |
| **Unknown chat template error** | Native runtime intentionally has no generic Jinja evaluator (`zwaan_chat_template.cpp:288-291`, `Z10B-10` fixed in Z8). | Use a supported family template or pre-render the prompt client-side; never expect silent ChatML fallback. |
| **`ZWAAN_STATUS_UNSUPPORTED` on model load** | Architecture, dtype (e.g. non-scaled `NVFP4`/`F8_E4M3`, `MXFP4` MoE graph), `mmproj`, or `mtp` sidecar is fail-closed. | Verify in [`matrices-and-limitations.md`](matrices-and-limitations.md) and `zwaan inspect <model.gguf>`. |
| **Swap growth / cold repack stall on 31 GiB host** | `ZWAAN_CPU_REPACK=1` creates anonymous duplicate buffers; `Q2_K` repack rejected. | Leave `ZWAAN_CPU_REPACK` unset on `<=32 GiB` hosts unless testing `D-11` Experiment C with watchdog protection. |

More general setup troubleshooting: [`docs/getting-started/troubleshooting.md`](../getting-started/troubleshooting.md).
