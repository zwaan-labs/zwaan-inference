# Z7 Roadmap Reconciliation & Architecture Contracts

- **Baseline commit:** `293fc970dea704ac914d0bfaf90a1c95f647404c` (`sprint/z7-arch-contracts`)
- **Status:** Design contract & read-only reconciliation (`v0.1.0-beta.5` release active in parallel; Z7 Main Merge Barrier **ACTIVE**; no version bumps, tags, merges, or community handoffs).
- **C ABI Baseline:** Frozen `47` `T zwaan_*` symbols ([`abi_symbols_47.txt`](../measurements/z6-final-report/provenance/abi_symbols_47.txt)); `diff -u` against `^ZWAAN_API ` declarations in [`include/zwaan_engine.h`](../../include/zwaan_engine.h) is **`EXACT_47_MATCH`**. Zero `libllama`, zero `libgomp`, zero new GGML patches *(local Z6/Z7 benchmarks used unpatched `ggml-base`; pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch` remains `INTERIM_RETAINED` across CI/release CPU builds and `scripts/build_backend.sh:162` under `D-04`/`Z10B-40`)*.
- **Related issues:** `Refs #96` (remains **OPEN** — never auto-close), `#94`, `#45`, `#30`, `#31` (**deferred/backlog**), `#40`, `#46`.

---

## 1. Roadmap vs Codebase Reconciliation (`293fc970`)

| Area / Issue | Already Shipped / Present at `293fc970` | Exact Remaining Gap / Disposition |
|---|---|---|
| **Z2/Z4.2 `PagedKvCache`** ([`zwaan_paged_kv.h`](../../engine/include_internal/zwaan_paged_kv.h), `zwaan_paged_kv_{alloc,seq,share,migrate}.cpp`) | Opt-in `PagedKvCache` with direct **slab-row scatter** (`ggml_set_rows` + dense `KQ_mask`, `zwaan_qwen2_layer_major.cpp:74-96`, `zwaan_qwen2_eval.cpp:561,651,663`), generation-safe `BlockHandle` (`id`, `generation != 0`), `exec_pins`, `PrefixIdentity` with full-field `operator==` (`zwaan_paged_kv_share.cpp:41-55`), default private isolation domain `"__private_seq_<id>_g<gen>"` (`zwaan_paged_kv_alloc.cpp:669-671`), full/partial-block COW, explicit seq-to-seq `zwaan_seq_fork_prefix`, strictly synchronous C ABI `zwaan_kv_migrate_seq` (`async_transfer=false` hardcoded at `zwaan_native_abi_exec.cpp:488`), internal `kv_source_layer` (`-1` own, `>=0` alias, `-2` recurrent skip), and `RecurrentStateStore` + `StateCompatDescriptor` (`zwaan_recurrent_state.h`, `zwaan_state_compat.h`). Contiguous `NativeKvCache` remains default. | **Issue `#30` open scope:** (1) true block-table paged attention (avoiding unused slab-span `KQ_mask` overhead under fragmentation), (2) async request-level DMA migration across C ABI (`[ABI-APPROVAL-NEEDED #1]`), (3) automatic cross-request tenant-scoped prefix cache (`[ABI-APPROVAL-NEEDED #2]` for ABI `isolation_domain`/attach). *(Post-Z7 update at `6c909ff7`: `"gguf_bytes:<size>"` fallback was removed in PR `#104`/`4081a82` in favor of verified full SHA-256 vs `instance_scoped_id`, and `zwaan_model_get_info` at `zwaan_native_abi_lifecycle.cpp:448-457` now populates `n_experts`, `n_experts_used`, `has_recurrent_state`, `has_sparse_indexer`, and `has_per_layer_embd`.)* |
| **Z3 Continuous Batching Scheduler** (`rust/crates/zwaan-core/src/scheduler/*`) | Authoritative single-owner `Scheduler<E: BatchEngine>` (`core.rs` **`1626L`**), 8-state lifecycle (`Queued -> Admitted -> Prefilling -> Decoding -> Completed/Cancelled/Failed -> Reclaimed`), generation-checked `SeqSlot`, `AdmissionController` (`admission.rs`, conservative `max_tokens` reserve, never silently truncates), bounded HOL-skip FIFO queue (`max_hol_skips`), chunked prefill, mixed/staged batching, anti-starvation step caps (`max_decode_consecutive_steps`, `max_prefill_consecutive_steps`), bounded `EventSink` + `SlowConsumerPolicy`, `fork_from_req` exact prefix/generation/`isolation_domain` guards (`core.rs:1151-1170`), `hardware.rs` snapshot (`None` for unavailable telemetry). | Split `core.rs` (`1626L > 1000L` hard ceiling) in Z7.0 before Z7.3 evolution. Missing dynamic admission from live `SafetyFloorTracker`, dynamic batch/ubatch scaling (4 GB -> 80 GB), decode-aware latency-budget fairness, preemption/recompute policy, and structured scheduling decision explanations. |
| **Z5/Z6 Adaptive Planner & Issue `#96`** (`planner/*`, `bench_report/*`) | PR `#99` (`7b25ce65`): bounded multi-candidate grid (`candidates.rs`), `PlanExplainability` (`performance_basis: "analytical_estimate_not_measured"`), `f16` lossless default, policy-gated `q8_0` (`hd % 32 == 0`, `hd <= 256`, `FA != off`), `q4_0` explicit experimental opt-in only (`#37`), `bench_report/native.rs` unified on `plan_native_placement`. `SafetyFloorTracker` (`safety_floor.rs`, PR `#97`). Z6.7 zero-patch persistent CPU thread pool (`#98`). | **Gaps (`Refs #96`):** (a) `OLMoE` `hetero_moe` selected by `plan_native_placement` while `zwaan_native_abi_lifecycle.cpp:342-345,497-500` fails closed (`Unsupported` in G3 dense native runtime); (b) Gemma E4B `-87.9 MiB` pre- vs post-CUDA-ctx-init free VRAM delta (`3783.1 -> 3695.2 MiB`) not surfaced in placement/budget contract; (c) `bench_report/mod.rs:351` reads `native_meta.get("backend")` while `native.rs:455` writes `"backend_name"`; (d) `ContextParams::default()` (`engine/types.rs:301-302`) hardcodes `4/8`; (e) `telemetry.rs` is `1192L` (`>1000L`); (f) `zwaan_admission.h:98-108` `effective_free_bytes()` conflates `0` = unknown vs `cg_free == 0`. |
| **`zwaand` Native In-Process Serving** (`rust/crates/zwaand/src/*`, **Issue `#45`**) | Default `--engine inprocess --engine-backend native` over `SchedulerWorker` (zero `llama-server`, zero `slot_lock` across HTTP/SSE). Working: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/{model_id}`, SSE streaming, per-request `CancelOnDropStream` + `RequestCancelHandle`, `constant_time_eq` Bearer auth middleware (`api.rs:231-275`), `allow_remote` + `api_token >= 16` config guard (`config.rs:541-557`), strict OpenAI schema validation (`openai_validate.rs`). | See §4 exact gap checklist: no `/ready`, no `X-Request-Id`, no in-process request timeout, no graceful drain on SIGTERM or `/api/models/switch`, no `Retry-After` on `429`, no `/api/models/unload`, no `DefaultBodyLimit` typed `413`, no server-side `max_tokens` cap, no `/metrics`, silent chat-template fallback (`inprocess.rs:463-466`), unvalidated `inprocess_paged_kv` setup (`inprocess.rs:766-788`), no soak tests (`#45`). |
| **Issue `#40` & `#94` & `#46`** | `#40`: `bench_report/native.rs` already runs native in-process `zwaan bench --share` (no `llama-server`). `#46`: `doctor.rs` native engine diagnostics already shipped; awaiting unit tests (native-only, ref-only, neither). | `#94`: `build_synthetic_prompt` (`bench.rs:123-132`) uses `reps = (target / 19).max(1)`, causing ~`3.25×` overshoot (`128 -> 416`); fix in Z7.0. `#46`: unit test gap (`#69` tracking, outside Z7 critical path). `#40`: verify JSON `"backend_name"` key fix and leave open/close per maintainer decision. |
| **Issue `#31` — Persistent Disk KV & Hybrid-State Serialization** | Internal `StateCompatDescriptor` & `evaluate_state_compatibility()` (`zwaan_state_compat.h:124-211`) exist in-memory only. No disk serializer, manifest writer, or quota manager ships. | **`DEFERRED / BACKLOG` (`status: blocked` on `#26` & `#27`).** Explicitly **OUT OF SCOPE** for Z7.0–Z7.6 unless the user expands scope after Z4 hybrid/recurrent state semantics stabilize. Do NOT freeze on-disk format or add save/load C ABI symbols now. |

> **Scope invariant:** Contiguous `NativeKvCache` remains the default comparison oracle until Z7.2 proves parity + fragmentation wins. `ZWAAN_CPU_REPACK` remains default OFF on constrained hosts (`REPORT.md:156`). `f16` remains lossless default (`quality_mode="exact"`); `q4_0` remains explicit experimental opt-in only (`#37`). `Issue #96` stays **OPEN** (`Refs #96` only).

---

## 2. Wave Dependency Graph & Independently Mergeable PR Slicing (Z7.0–Z7.6)

```mermaid
flowchart TD
    Z6["Z6 Baseline (293fc970, 47 ABI, beta.5 barrier)"]
    Z70A["Z7.0A: PLE Contiguous Experiment (isolated A/B, optional)"]
    Z70B["Z7.0B: Structural Debt Splits (telemetry/, scheduler/core, #94, #205, defaults)"]
    Z70C["Z7.0C: Canonical Plan/Bench/Serve Contract & CUDA-Init Delta (Refs #96)"]
    Z71["Z7.1: zwaand Serving Hardening (Issue #45 foundation)"]
    Z72["Z7.2: G4 Paged KV (block-table attn, hetero/SWA/hybrid, rollback)"]
    Z73["Z7.3: Hardware-Adaptive Scheduler & Dynamic Batching"]
    Z74["Z7.4: In-Memory Radix Prefix Cache (exact identity, COW, isolation)"]
    Z75["Z7.5: Closed-Loop Resource Adaptation (SafetyFloorTracker + hysteresis)"]
    Z76["Z7.6: nootxlm Serving Extension & Matched Regression Gate"]
    ABI["ABI Gate: Explicit User Approval Required (async mig / iso-domain)"]
    DEF["DEFERRED: Issue #31 Disk KV/Hybrid Serialization"]

    Z6 --> Z70A
    Z6 --> Z70B
    Z6 --> Z70C
    Z70B --> Z71
    Z70C --> Z71
    Z70B --> Z72
    Z70C --> Z72
    Z70B --> Z73
    Z71 --> Z73
    Z72 -.->|"optional ABI expansion"| ABI
    ABI -.-> Z74
    Z72 --> Z74
    Z73 --> Z74
    Z70B --> Z75
    Z73 --> Z75
    Z71 --> Z76
    Z73 --> Z76
    Z74 --> Z76
    Z75 --> Z76
    Z72 -.->|"future, after #26/#27"| DEF
```

| PR Slice | Branch / Owner Scope | Allowed Files | Depends On | ABI Impact | Independent Merge Gate |
|---|---|---|---|---|---|
| **Z7.0A** | `sprint/z7.0-ple-experiment` | Isolated PLE A/B report (never blocks serving) | `293fc970` | 0 new | Matched A/B + numerical parity; GO/NO-GO only |
| **Z7.0B** | `sprint/z7.0-foundation-planner-debt` (PR 1) | `telemetry.rs -> telemetry/`, `scheduler/core.rs -> scheduler/*`, `engine/types.rs`, `safety_floor.rs`, `bench.rs` (`#94`) | `293fc970` | 0 new | `<1000L` all touched files, zero behavior change, partial-SMT/flat-CPU/cgroup tests, fmt/clippy/test |
| **Z7.0C** | `sprint/z7.0-foundation-planner-debt` (PR 2) | `planner/*`, `bench_report/{mod,native}.rs` (`Refs #96`) | Z7.0B | 0 new | `backend_name` fix, `hetero_moe` G3 fail-closed, CUDA-ctx-init reserve delta, zero silent mutation |
| **Z7.1** | `sprint/z7.1-native-serving` (split PRs: 1a probes/IDs/limits/auth, 1b drain/timeout/unload/metrics/parity) | `rust/crates/zwaand/{src,tests}/*` | Z7.0C seam (can start parallel on `293fc970`) | 0 new | All §4 checklist tests green; zero `libllama`/`llama-server` default fallback |
| **Z7.2a** | Internal `PagedKvCache` block-table attention & SWA/hybrid capability gates | `engine/src/zwaan_paged_kv_*.cpp`, `zwaan_qwen2_*.cpp` | Z7.0B, Z7.0C | 0 new | Contiguous vs paged numerical parity, `initcheck`/`memcheck`/`racecheck`, `47` ABI exact match |
| **Z7.2b** | Async DMA migration & ABI surface (optional) | `include/zwaan_engine.h`, `zwaan_native_abi_*.cpp` | Z7.2a + **ABI Gate** | **`[ABI-APPROVAL-NEEDED #1]`** | Explicit approval before touching header/exports |
| **Z7.3** | Hardware-adaptive scheduler (`core/` submodules) | `rust/crates/zwaan-core/src/scheduler/*` | Z7.0B, Z7.1 | 0 new | Synthetic 4 GB..80 GB matrix, fairness/starvation, rollback safety |
| **Z7.4a** | Single-context in-memory Radix prefix index (Rust-side, explicit `zwaan_seq_fork_prefix`) | `zwaan-core/src/scheduler/*`, `engine/` real `model_sha256` | Z7.2a, Z7.3 | 0 new | Exact token equality, zero cross-tenant leak, cold vs warm telemetry |
| **Z7.4b** | Cross-request ABI `isolation_domain` + attach/seal (optional) | `include/zwaan_engine.h`, `zwaan_native_abi_*.cpp` | Z7.4a + **ABI Gate** | **`[ABI-APPROVAL-NEEDED #2]`** | Explicit approval before touching header/exports |
| **Z7.5** | Closed-loop resource adaptation (`SafetyFloorTracker` -> admission/batch caps) | `zwaan-core/src/{safety_floor,telemetry,scheduler}/*` | Z7.0B, Z7.3 | 0 new | Hysteresis/anti-oscillation sim tests (Linux/Win/macOS/UMA), explicit-wins |
| **Z7.6** | `nootxlm` serving extension schema + soak harness + regression gate | `rust/crates/zwaan-cli/src/bench_report/*`, `docs/benchmarks/` | Z7.1, Z7.3–Z7.5 | 0 new | Preserves original run sheet verbatim; matched Z6 single-req gate |

---

## 3. Canonical `plan` / `bench` / `serve` Placement & CUDA-Ctx-Init Reserve Contract

All three entrypoints (`zwaan plan`, `zwaan bench --share`, `zwaand` native in-process) MUST route through a **single canonical planning + admission reconciliation path** in `zwaan-core::planner`:

1. **Single planning source:** `plan_native_placement(cfg, gpu, free_ram_mib, model_path)` (`planner/native_plan.rs:246`). Neither `bench_report/native.rs` nor `zwaand/src/inprocess.rs` may invent alternate `n_gpu_layers`, `kv_cache_type`, `num_ctx`, or `n_cpu_moe` defaults.
2. **Pre- vs post-CUDA-ctx-init VRAM headroom contract (Gemma E4B `-87.9 MiB` finding, `REPORT.md:174`):**
   - **Root cause:** `zwaan plan` samples driver free VRAM *before* any CUDA context is created (`3783.1 MiB` on RTX 3050 Ti -> `partial_gpu 27/42`, `full_gpu_feasible=true` at `512/1024`), while `zwaan bench --share` creates `NativeEngine` first and samples *after* CUDA context initialization (`3695.2 MiB` -> `partial_gpu 25/42`, `full_gpu_feasible=false`), producing a **`-87.9 MiB`** delta.
   - **Contract fields (additive in `NativeExecutionPlan` / `PlanExplainability`, zero breaking renames):**
     - `vram_measurement_phase`: `"pre_cuda_init"` vs `"post_cuda_init"` (explicitly recorded — never silently equated).
     - `cuda_ctx_init_reserve_bytes`: non-zero measured or conservative estimated CUDA/backend context-init reserve subtracted when planning from `"pre_cuda_init"` telemetry (`0` on CPU-only / UMA where VRAM is not discrete, or when already `"post_cuda_init"`). Never fabricate a GPU-model-hardcoded constant: prefer engine-reported live post-init `free_vram_bytes` delta when a handle is open, else record `cuda_ctx_init_reserve_basis: "estimated"` vs `"measured"`.
     - `pre_init_free_vram_bytes`, `post_init_free_vram_bytes` (`Option<u64>`), `headroom_delta_bytes` (`Option<i64>`) exposed consistently in `plan --json`, `bench --share --json`, and `zwaand` load diagnostics / `/api/status`.
   - **Re-reconciliation step (`bench` & `serve`):** After opening the engine/device (post-init), re-check the selected plan against *live* post-init `free_vram_bytes`. If headroom dropped:
     - Under `AUTO_NUM_CTX` / auto `n_gpu_layers`: re-run canonical planner with post-init VRAM and record the reconciliation delta + reason (`"reconciled_post_cuda_init"`).
     - Under **explicit** user `num_ctx`, `n_gpu_layers`, `kv_cache_type`, or `vram_reserve_mib`: **fail closed** with typed budget error — never silently shrink context, lower `n_gpu_layers`, or downgrade KV codec.
3. **Runtime-capability compatibility gate (OLMoE `hetero_moe` vs G3 native runtime):**
   - Today `plan_native_placement` returns `Ok(HeteroMoe)` for `OLMoE-1B-7B` (`REPORT.md:175`), while `zwaan_native_abi_lifecycle.cpp:342-345,497-500` returns `ZWAAN_STATUS_UNSUPPORTED` (`"MoE CPU offload / regex tensor overrides are unsupported in G3 dense native runtime"`).
   - **Contract:** Canonical planner MUST accept/query runtime execution capabilities (e.g., `supports_moe_cpu_offload`, `supports_tensor_overrides`, `supports_p3_layer_major`, `supports_adaptive_mtp`). When `native_engine == true` and the active native runtime lacks `HeteroMoe` / `tensor_overrides` / `P3`:
     - If an alternative **supported** placement exists without mutating explicit user settings (e.g., dense `full_gpu`/`partial_gpu`/`cpu_only` when no explicit `n_cpu_moe`/`tensor_overrides`), evaluate and rank only runtime-supported candidates (recording `HeteroMoe` in `explainability.rejected_candidates` with `"unsupported_by_runtime: g3_dense_native"`).
     - If **no** supported placement fits, or the user explicitly asked for `n_cpu_moe`/`tensor_overrides`/`P3`, **fail closed** with typed `Unsupported` error carrying structured reason + actionable hint (never return an unexecutable plan as `Ok`!).
4. **Invariants:**
   - Explicit user settings (`num_ctx`, `n_gpu_layers`, `n_cpu_moe`, `kv_cache_type`, `kv_offload`, `vram_reserve_mib`, `threads`, `threads_batch`, `flash_attn`) are **never** silently mutated.
   - `f16` stays lossless default (`quality_mode="exact"`); `q8_0` auto-candidacy stays gated by `hd % 32 == 0 && hd <= 256 && FA != off`; `q4_0` remains explicit opt-in (`#37`).
   - Fix `bench_report/mod.rs:351` (`native_meta.get("backend")` -> `"backend_name"` matching `native.rs:455`) and `ContextParams::default()` (`engine/types.rs:301-302` hardcoded `4/8` -> `default_cpu_threads()`).
   - `zwaan_admission.h:98-108`: distinguish `cg_free == 0` when `cgroup_limit_bytes > 0 && cgroup_current_bytes >= cgroup_limit_bytes` from `"unknown"` (`0` on Win32 / uninitialized fixtures) via an explicit out-param or `std::optional` / helper check (internal C++ only; 0 ABI impact).

---

## 4. Z7.1 `zwaand` Serving Gap Checklist (Issue `#45` Foundation)

| Capability | Status at `293fc970` | Exact Evidence | Required Z7.1 Contract |
|---|---|---|---|
| **Native in-process serving** | **SHIPPED** | `main.rs:44-49`, `inprocess.rs:1-10`, `inprocess_http.rs:1-5` | Default `--engine inprocess --engine-backend native`. Zero `libllama`/`llama-server` default or fallback path. |
| **Single-owner `zwaan_context_t` safety** | **SHIPPED** | `inprocess.rs:365-375` (`SchedulerWorker` sole owner; HTTP never acquires `slot_lock` or raw ctx pointer) | Preserve single-thread ownership on `SchedulerWorker`; never share `&mut zwaan_context_t` across tasks; HTTP only communicates via `SchedulerHandle` + bounded channels. |
| **OpenAI routes & SSE streaming** | **PARTIAL** | `api.rs:298-302`, `openai.rs:585-784`, `inprocess_http.rs:130-429` | Verify exact `finish_reason` (`"stop"`, `"length"`, `"cancelled"`), `usage` (including `stream_options.include_usage`), SSE `[DONE]`, and `/v1/models/{model_id}`. Ensure `/v1/embeddings` on native returns typed `501`/`400` instead of trying dead subprocess URL (`openai.rs:782-783`!). |
| **`/health` vs `/ready` separation** | **GAP** | `api.rs:309,340-359` (only `/health`, always HTTP `200` even in `STARTING`/`STOPPED`/`ERROR`) | Keep `/health` unauthenticated liveness (`200` if process responsive). Add `/ready` returning `200` **only** when model loaded, scheduler alive, and not draining/unloading; else `503` with typed JSON `{ready: false, state, reason}`. |
| **`X-Request-Id` propagation** | **GAP** | `openai_validate.rs:88-107` (no `request_id`); `inprocess_http.rs:195` (body-only after submit) | Middleware honors safe inbound `X-Request-Id` (bounded length, ASCII `[A-Za-z0-9._:-]`) or generates monotonic/UUIDv4 ID. Echo on **all** HTTP response headers (incl. `400/401/413/429/503/504`), include in typed OpenAI error JSON, and attach to structured `tracing` spans. |
| **Client disconnect cancellation** | **PARTIAL** | `inprocess.rs:43-97` (`CancelOnDropStream`), `inprocess_http.rs:337-344,420` | Already works for SSE streams; **gap:** non-streaming `handle_openai_inprocess` (`inprocess_http.rs:203-229`) spawns a detached task (`tokio::spawn`) that keeps running if the HTTP client disconnects before JSON response completes! Attach drop guard to non-streaming future too. |
| **Per-request timeout (`504`)** | **GAP (native)** | Only proxy path uses `tokio::time::timeout` (`openai.rs:356,422`); `inprocess_http.rs` has **no** timeout | Wrap both non-streaming and streaming native in-process requests with `config.request_timeout_secs`, firing `active.cancel.cancel()` + slot reclamation + typed `504` (non-stream) or SSE error event + `[DONE]` (stream). |
| **Graceful shutdown & switch drain** | **GAP** | `main.rs:246-252` calls `trigger_cancel()` then immediately `rt.unload().await`; `api.rs:711-714` uses `slot_lock` which `inprocess_http.rs` never holds | Add `draining: AtomicBool` (flips `/ready -> 503`, rejects new admissions with `503 Retry-After`), wait up to bounded `drain_timeout` for `active_requests == 0` (then cancel leftovers), **before** calling `rt.unload()`. Fix `inprocess.rs:271` `cancel_active()` `try_read()` silent miss. |
| **Bounded queue + `429` + `Retry-After`** | **PARTIAL** | `openai.rs:159-173`, `inprocess_http.rs:99-105` return `429` without `Retry-After` | Add `Retry-After` header (integer seconds >= 1, derived from current step latency/queue depth estimate or default `1`) to **both** semaphore-full and scheduler `QueueFull` `429` responses. |
| **`/api/models/unload`** | **GAP** | `api.rs:288-297` only exposes `/api/models/switch`; `rt.unload()` exists (`inprocess.rs:281`) | Add `POST /api/models/unload` (authenticated, acquires `switch_lock`, drains active requests with bounded timeout, calls `rt.unload()`, invalidates caches, transitions `/ready -> 503`). |
| **Auth hardening** | **PARTIAL** | `api.rs:231-275` (`constant_time_eq`), `config.rs:541-557` (non-loopback requires `allow_remote=true` + `api_token >= 16`) | Compare SHA-256 digests (or fixed-len pad) in `constant_time_eq` to eliminate length-branch leak (`api.rs:232`); normalize `expected.trim()`; verify auth covers `/v1/*`, `/api/*`, and `/metrics` (optional config? default protected on remote); keep `/health` & `/ready` probe policy explicit (never leak tokens in logs/errors). Verify `api_token` never serialized into error messages. |
| **Body / ctx / `max_tokens` limits** | **GAP** | No `DefaultBodyLimit` in `build_router` (`api.rs:287-313`); `max_tokens` capped only at `u32::MAX` (`inprocess_http.rs:150-155`) | Install explicit bounded request body limit returning typed OpenAI `413` JSON; enforce configurable `max_output_tokens` cap returning typed `400` (never silently clamp explicit user `max_tokens` unless documented, prefer reject!); keep `prompt_tokens + max_tokens > n_ctx` typed `400` reject (no truncation). |
| **Operational metrics (`/metrics`)** | **GAP** | `inprocess.rs:247-269` has `scheduler_snapshot()`, not exposed over HTTP | Add off-hot-path `/metrics` (Prometheus text and/or JSON via `Accept` or `/api/metrics`): queue depth, active requests, admitted/rejected/cancelled/timed_out/completed totals, TTFT/ITL/latency snapshots (histograms or bounded ring percentiles — zero unbounded Vec!), readiness state, and cached `SafetyFloorReport` snapshot without locking the `SchedulerWorker` hot loop. |
| **Tokenization / template parity** | **GAP** | `inprocess.rs:462-466` silently falls back to `format_fallback_chat(msgs)` if `apply_chat_template` fails (same in `bench_report/native.rs:115-117`) | Surface explicit error when a model declares `has_chat_template == true` and `apply_chat_template` fails (never silently corrupt prompt format). Add parity tests verifying HTTP chat/completion formatting matches direct `NativeModel::{apply_chat_template,tokenize}`. |
| **Paged KV guard in `zwaand`** | **GAP** | `inprocess.rs:766-788` sets `host_blocks = 8.min(total_blks)` blindly without arch/SWA/hybrid checks | Fail closed if `inprocess_paged_kv == true` on an unsupported architecture or configuration per §5 capability matrix. |
| **File size ceiling** | **RISK** | `api.rs` `878L`, `inprocess.rs` `807L`, `supervisor.rs` `802L`, `openai.rs` `784L` | Extract cohesive submodules (`auth.rs`, `metrics.rs`, `middleware.rs`, `lifecycle.rs`) before adding code so every file stays `<1000L` (target `<800L`). |

---

## 5. Z7.2 G4 Paged KV Architecture, Capability Matrix & 47-Symbol C ABI Audit

### 5.1 Current Design vs G4 Target
- **Current (Z2/Z4.2):** `PagedKvCache` allocates per-layer 2D slabs `[n_embd_kv, total_blocks * block_size]`, scatters tokens via `ggml_set_rows` into physical rows, and attends over `[0..active_kv_pad)` using a **dense `KQ_mask`** (`zwaan_qwen2_eval.cpp:651,663`). Under fragmentation (freed holes in the middle of the slab), attention still scans unused slab rows inside `active_kv_pad`.
- **G4 Evolution (measure before optimizing, `#30`):**
  1. Benchmark fragmentation-driven `active_kv_pad` waste and attention overhead against contiguous `NativeKvCache` across 1/4/8/16/32 clients.
  2. Design **true block-table paged attention** (indirect block-index lookup per `(seq, logical_block)`) only where slab-span scanning measurably degrades latency/bandwidth; keep slab-row scatter as fallback where `ggml` backend lacks paged FA kernel.
  3. **Quant block alignment vs token page size (CRITICAL separation):**
     - **GGML quant block alignment** operates along the **`head_dim` (`ne[0]`)** axis (`ggml_blck_size(type_k/v) == 32` for `Q8_0`/`Q4_0`, `zwaan_paged_kv_alloc.cpp:146-152`). `head_dim_k % blck_k == 0` and `head_dim_v % blck_v == 0` are mandatory; quantized V requires `flash_attn=true` (`:154-156`); F32 forbids `flash_attn=true` (`:157-159`).
     - **Logical token page size (`block_size`, default `16`, `1..=1024`)** operates along the **sequence position (`ne[1]`)** axis (`total_slots = n_blocks * block_size`). It is independent of quant block size (`32`), though **GPU Flash-Attention padding alignment** rounds slab capacity up to multiples of `256` (`zwaan_qwen2_create.cpp:226-229`) and buffer offsets align to `max(ggml_backend_buft_get_alignment(buft), 32)` (`zwaan_paged_kv_alloc.cpp:381`).
     - **Mixed per-layer KV dtype gap:** `zwaan_qwen2_create.cpp:121-132` currently **disables** `resolve_mixed_kv_dtypes` when `cfg.paged_kv == true`! Wide-head (`hd=512`) models (Gemma 4) must either keep `f16` or add per-layer `type_k/v` support to `PagedKvCache` slabs in Z7.2.

### 5.2 Architecture Capability Matrix (Z7.2)

| Architecture Family | Attention / State Shape | Current `PagedKvCache` Support (`293fc970`) | Z7.2 Contract & Contiguous Fallback Rule |
|---|---|---|---|
| **Dense Full-Attn** (`qwen2`, `qwen3`, `llama`) | Uniform `(n_head_kv, head_dim)`, global causal mask | **Supported (opt-in)** via slab-row scatter + dense `KQ_mask` | Primary Z7.2 block-table paged-attn target. Fallback to contiguous `NativeKvCache` on CPU/backend without paged FA kernel or when `paged_kv=false`. |
| **MoE** (`olmoe`, `gemma4-26b`, `qwen35moe`, `qwen4`) | Dense/hetero attn KV + routed experts | **Engine-internal only** (`zwaan_moe_split_prefill.cpp:347`); C ABI G3 rejects `n_cpu_moe`/`tensor_overrides`/`P3` (`zwaan_native_abi_lifecycle.cpp:342-345,497-500`) | First unify G4 MoE execution behind native ABI (`0` new symbols; structs already exist). Paged KV supports shared `kv_source_layer` slabs once G4 MoE routing lands; until then fail closed (`Unsupported`). |
| **SWA / Hetero Per-Layer** (`gemma3`, `gemma4-E4B`) | Sliding-window + global layers; `hd=512` global (`gemma4`); optional `kv_source_layer` aliasing | **Partial (no SWA ring!)** — `swa_ring = !cfg_.paged_kv && kv_.is_swa_ring_active()` (`zwaan_qwen2_graph.cpp:257`, `zwaan_qwen2_create.cpp:291`). Paged KV allocates full-ctx rows for SWA layers and disables `resolve_mixed_kv_dtypes` (`:121-128`). | Add per-layer SWA window eviction/ring-block recycling + per-layer dtype (`f16` promoted when `hd > 256`). Fallback to contiguous `NativeKvCache` (with SWA ring) when `paged_kv` would exceed VRAM budget vs contiguous ring. |
| **Hybrid / Recurrent** (`qwen35`, `qwen3next`, `qwen4exp`) | Gated DeltaNet / SSM / ShortConv O(1) state + attention KV + Qwen4 PLE conv + QSA K-pool | **Partial (internal store wired)** — `kv_source_layer[il] == -2` skips KV slabs (`zwaan_paged_kv_alloc.cpp:196`); `RecurrentStateStore` runs alongside with tx backups & tier migration (`zwaan_qwen2_eval.cpp:150-189`). | **Atomic joint ownership invariant:** KV + recurrent/conv/PLE-conv/QSA-kpool MUST advance, migrate, fork, checkpoint, and roll back **together**. Partial restore is strictly rejected (`IncompatibleRecurrent` / `ZWAAN_STATUS_CONTEXT_INVALID`). Fallback to contiguous KV + `RecurrentStateStore` whenever joint paged checkpointing is unavailable or `n_seq_max > 1` without verified per-seq tx isolation. |

### 5.3 Rollback, Cancellation & Failure Rules
- **Transactional batch execution:** `prepare_batch_write` captures `saved_seq_n_used`, `saved_seq_blocks`, `saved_seq_tokens`, `saved_block_valid`, and holds `exec_pins` until `release_exec_pins()` (`zwaan_paged_kv.h:167-191`); `deferred_releases` keeps old COW blocks alive until `commit_batch_write`.
- **Mid-batch failure / cancellation:** Call `abort_batch_write` for KV and `recr_.abort_batch_write` (or `eval_batch` `pre_snaps` restore) for hybrid models (`zwaan_qwen2_eval.cpp:180-189`). If **either** restore fails, immediately mark context invalid (`invalidated_=true` -> `ZWAAN_STATUS_CONTEXT_INVALID`), forcing caller recreation. Zero silent partial corruption.
- **Fallback to contiguous KV:** Allowed **only** at context-creation time when `paged_kv` is `"auto"`/policy-driven, **logged explicitly** in plan/stats (`paged_kv_active=false`, `fallback_reason`). If caller **explicitly** requested `zwaan_context_create_paged`, fail closed with `ZWAAN_STATUS_UNSUPPORTED` / `ZWAAN_STATUS_OUT_OF_MEMORY` — never silently fall back to contiguous KV.

### 5.4 Strict 47-Symbol C ABI Neutrality Audit

Baseline: `docs/measurements/z6-final-report/provenance/abi_symbols_47.txt` (`47` symbols, verified `EXACT_47_MATCH` against `include/zwaan_engine.h`).

| Z7 Feature | Needs New C ABI Symbol? | Audit Details |
|---|---|---|
| Z7.0B/C Debt, Planner, `#94`, `#205`, CUDA-init delta | **NO (`0` new)** | Pure Rust / internal C++ header (`zwaan_admission.h`). |
| Z7.1 `zwaand` serving hardening (`#45`) | **NO (`0` new)** | Pure Rust (`rust/crates/zwaand/`). |
| Z7.2a Block-table paged attn, SWA ring blocks, per-layer KV dtype, real `model_sha256` at load, populating existing `zwaan_model_info_t` fields | **NO (`0` new)** | All internal to `engine/` behind existing `zwaan_context_create_paged`, `zwaan_eval_batch`, `zwaan_model_get_info` (`zwaan_native_abi_lifecycle.cpp:447-454` already declares `n_experts`, `has_recurrent_state`, `has_sparse_indexer`, `has_per_layer_embd`). |
| G4 MoE / `n_cpu_moe` / `tensor_overrides` / `P3` via native ABI | **NO (`0` new)** | `zwaan_model_params_t` (`include/zwaan_engine.h:204,211-212`) and `zwaan_context_params_t` (`:249-252,257-263`) already expose these fields. |
| Z7.3 Adaptive scheduler & dynamic batching | **NO (`0` new)** | Pure Rust (`zwaan-core/src/scheduler/*`) calling existing `zwaan_eval_batch`. |
| Z7.4a Single-context Rust Radix prefix cache via `zwaan_seq_fork_prefix` | **NO (`0` new)** | Rust manages exact token trie over live same-domain `seq_id`s inside one `zwaan_context_t`. |
| Z7.5 Closed-loop `SafetyFloorTracker` adaptation | **NO (`0` new)** | Pure Rust + existing `zwaan_context_get_telemetry` / `zwaan_context_get_exec_stats`. |
| Z7.6 `nootxlm` serving extension schema | **NO (`0` new)** | Pure Rust (`bench_report/*`) + docs. |
| **Async request-level KV migration (`#30`)** | **YES — `[ABI-APPROVAL-NEEDED #1]`** | `zwaan_kv_migrate_seq` (`include/zwaan_engine.h:554-557`, `zwaan_native_abi_exec.cpp:488`) hardcodes `async_transfer=false`. Exposing non-blocking begin/poll/complete/cancel DMA across C ABI requires new symbol(s). **NOT pre-approved.** Keep synchronous across ABI (or internal C++ only) unless explicitly approved. |
| **ABI `isolation_domain` / `attach_cached_prefix` / `seal_seq_prefix` (`#30`, Z7.4b)** | **YES — `[ABI-APPROVAL-NEEDED #2]`** | `set_seq_isolation_domain` (`zwaan_paged_kv.h:270`), `seal_seq_prefix` (`:288`), and `attach_cached_prefix` (`:290`) are C++-internal only. Unset sequences default to private per-`seq_id` domains, blocking C-ABI-level multi-request unreferenced prefix caching across tenants. **NOT pre-approved.** Use Z7.4a zero-ABI path until explicitly approved. |
| **Persistent disk KV/hybrid save/load (`#31`)** | **DEFERRED — `[ABI-APPROVAL-NEEDED #3 (if un-deferred)]`** | Out of scope (`status: blocked` on `#26`/`#27`). Do NOT design or add ABI symbols now. |

> **ABI struct-layout rule:** Do **NOT** append fields to existing POD structs inside `ZWAAN_ENGINE_ABI_VERSION == 1` without explicit maintainer approval and `struct_size` backward-compat tests.

---

## 6. Z7.3 Hardware-Adaptive Scheduler & Continuous Batching Contract

Builds on the Z7.0B-split `zwaan-core/src/scheduler/*` submodules (preserving `core.rs` 8-state lifecycle, `SeqSlot`, `AdmissionController`, and `EventSink`).

1. **Dynamic admission:** Combine static KV slot/token check (`admission.rs:189-195`) with live `SafetyFloorTracker` headroom snapshot (read lock-free via `Atomic*`/arc-swap off the hot loop). Reject permanently impossible requests (`prompt + max_tokens > n_ctx`, invalid sampling, `needed > kv_token_capacity`) immediately at `submit()`; hold temporarily un-admittable valid requests in the bounded FIFO queue (subject to `max_hol_skips`).
2. **Chunked prefill & mixed/staged batching:** Keep `prefill_chunk_size <= max_batch_tokens <= n_ubatch`. Dynamically shrink `prefill_chunk_size` when active decode count rises or ITL p95 approaches target SLO, ensuring prefill chunks never starve decode ITL (and vice versa). Retain `enable_mixed_batch=false` staged fallback for backends/graphs exhibiting `cudaErrorGraphExecUpdateFailure (910)` re-capture spikes (`post-alpha-backlog.md:12`).
3. **Decode-aware fairness & starvation prevention:**
   - Bound consecutive decode-only steps (`max_decode_consecutive_steps`) and consecutive prefill-only steps (`max_prefill_consecutive_steps`).
   - Track per-request `queue_wait_ms` and `hol_skips`; age priority monotonically so long prompts cannot starve behind short prompts indefinitely and waiting decodes keep deterministic ITL bounds.
   - Maintain per-request `SlowConsumerPolicy` (`PauseScheduling` with timeout or `CancelOnFull`) so one stalled SSE client never blocks peers.
4. **Preemption / recompute policy:**
   - **Default (conservative):** With `conservative_output_reservation=true` (`types.rs:147`), admitted requests hold their full `prompt + max_tokens` budget and do **not** require mid-decode preemption.
   - **Opt-in overcommit mode:** Only when explicitly enabled (and **never** silently on hybrid/recurrent models without verified checkpointing), evict lowest-priority / youngest / longest-remaining-output sequence using exact **recompute-from-prefix** (discard KV, re-queue at front with retained token IDs + `preemption_count` metric) OR **host-tier offload** (only when `paged_kv && host_blocks > 0` and sync/async migration is safe). Cap max preemptions per request to prevent livelock; if exceeded, fail fast or elevate priority.
5. **Hardware scaling (4 GB laptop -> 80 GB datacenter GPU, zero hardcoded GPU names):**
   - Derive `max_active_seqs`, `max_batch_tokens`, `prefill_chunk_size`, and `n_ubatch` strictly from discovered capabilities: `kv_token_capacity` (computed from live post-init free VRAM minus safety reserve), `n_ubatch` / compute-workspace ceiling, backend kind (`cpu` vs `cuda`/`rocm`/`vulkan`/`metal`), SM/core count, and `is_unified_memory`.
   - **4 GB discrete laptop** (e.g., RTX 3050 Ti): small `max_active_seqs` (`1..=4` bounded by KV budget), conservative `prefill_chunk_size` (`64..=128`), `conservative_output_reservation=true`, strict `vram_free_floor_bytes`.
   - **80 GB datacenter GPU**: naturally scales up to higher `max_active_seqs` (within `SchedulerConfig` validated cap, raise cap only with measured scaling data), larger `max_batch_tokens`/`prefill_chunk_size` (`512..=2048+` gated by `n_ubatch` and measured compute-bound knee).
6. **Explainable decisions:** Emit compact structured decision reasons (enum + bounded fields, zero hot-path string formatting unless debug/telemetry enabled) on admission, deferral (`queue_hol_skip`, `kv_budget_wait`, `safety_floor_throttle`), chunk sizing, preemption, and rejection.

---

## 7. Z7.4 RadixAttention-Style In-Memory Prefix Cache Contract

Strict **in-memory only** (`Issue #31` disk persistence remains **deferred**).

1. **Exact token-prefix identity (NEVER hash-only, NEVER text equality):**
   - Key MUST match **every** field in `PrefixIdentity` (`zwaan_paged_kv.h:72-88`, `zwaan_paged_kv_share.cpp:41-55`) **plus** tokenizer identity:
     - `isolation_domain` (tenant/session scope; unset => private per-request domain, cross-tenant sharing **disabled by default**)
     - `model_sha256` (**real SHA-256**, replacing `zwaan_qwen2_create.cpp:253` `"gguf_bytes:<size>"` fallback!) + `model_revision`
     - `tokenizer_sha256` (or verified GGUF tokenizer metadata digest — distinguishes identical weight bytes paired with mutated vocab/special tokens)
     - `arch_kind`, `adapter_id`, `rope_config`, `exec_config` (backend/FA/rotation/accum semantics via `StateCompatDescriptor`)
     - `type_k`, `type_v`, `block_size`, `pos_start`, `compat_digest`
     - Full exact `token_ids` slice (`operator==` element-wise; hash bucket collisions counted in `hash_collisions` and resolved by exact comparison)
   - For hybrid/recurrent models: prefix boundary is **only** valid where an intact, checksum-verified `RecurrentStateSnapshot` matches the **exact** KV block boundary and `RecurrentStateSchema` (Benny Labs rule: discover boundaries empirically; never hardcode `784`).
2. **Delivery phasing (respecting frozen 47 ABI):**
   - **Z7.4a (0 new ABI):** Rust-side radix trie inside `zwaan-core::scheduler` tracking live/retained same-domain sequences inside a single `zwaan_context_t`, invoking existing `zwaan_seq_fork_prefix` with exact `prefix_len`, exact `generation`, and matching `isolation_domain` (`core.rs:1151-1170`). Safe default: explicit opt-in tenant `isolation_domain` or single-session reuse only.
   - **Z7.4b (`[ABI-APPROVAL-NEEDED #2]`):** Expose C ABI `isolation_domain` + `seal`/`attach_cached_prefix` to reuse unreferenced sealed blocks after parent sequence completion.
3. **Shared refcounting, COW & eviction under pressure:**
   - Reuse `BlockHandle` generation checks, `ref_count`, `exec_pins`, and `SharedImmutable -> PrivateWritable` COW copy on divergence (`zwaan_paged_kv_share.cpp`).
   - Evict **only** blocks with `ref_count == 0 && exec_pins == 0 && !mig_pending`. Order eviction by LRU (`last_access_tick`) bounded by `max_cached_blocks` and live `SafetyFloorTracker` headroom (proactive shrink under elevated pressure).
4. **Strict tenant/session isolation:**
   - `"__private_seq_"` prefix remains reserved and rejected from callers (`zwaan_paged_kv_seq.cpp:367-370`).
   - Unspecified `isolation_domain` never matches any other request's cached prefix.
   - Cross-tenant reuse is strictly forbidden unless an explicit, auditable shared-system-prompt domain is configured by the operator.
5. **Cold vs warm telemetry (Benny Labs reuse-economics rule, `post-alpha-backlog.md:11,71`):**
   - Track and report: `prefix_hits`, `prefix_misses`, `compatible_hits`, `incompatible_rejections`, `hash_collisions`, `reused_tokens`, `evictions`, `cow_copies`, `cow_bytes`, `lookup_us`, `prepare_us`, `restore_us`, `miss_overhead_us`, cold vs warm TTFT, and **amortized end-to-end cost** across hit rates (never report only best-case 100% hit speedups).

---

## 8. Z7.5 Closed-Loop Resource Adaptation Contract

Connects existing `SafetyFloorTracker` (`rust/crates/zwaan-core/src/safety_floor.rs`) and `zwaan_admission.h` signals into bounded runtime control loops — sampled **outside** the decode hot path (`100 ms` polling or step-boundary cadence; Z6 measured `-1.90%` overhead at `100 ms`, `REPORT.md:154`).

1. **Dynamic floors (zero hardcoded machine constants):**
   - `host_available_floor_bytes = clamp(6% effective_total_ram, 256 MiB, 2048 MiB)` (`safety_floor.rs:130-140`, mirrors `zwaan_admission.h:110-126`; honors cgroup v2 `memory.max`/`memory.current` + `inactive_file`).
   - `swap_free_floor_bytes = swap_total / 8` (Linux only; `NOT_APPLICABLE` on Windows/no-swap/macOS).
   - `win_commit_avail_floor_bytes` (Windows `ullTotalPageFile`/`ullAvailPageFile` tracked **separately** from Linux swap).
   - `vram_free_floor_bytes = vram_reserve_bytes` (discrete GPU only; `NOT_APPLICABLE` on UMA / CPU-only).
   - **Zero UMA double-counting:** When `is_unified_memory == true` (Apple Silicon, Intel/AMD iGPU), VRAM and host RAM share one pool — **never** sum `free_ram + free_vram` or enforce independent `vram_free_floor_bytes` (`safety_floor.rs:65-73,414-420`). Note hybrid Optimus iGPU+dGPU stays discrete (`safety_floor.rs:590-612`).
2. **Cross-OS platform telemetry:**
   - **Linux:** `/proc/meminfo`, cgroup v2 (`cg_free == 0` distinguished from unknown per §3), `/proc/swaps` + zram `mm_stat`, `/proc/pressure/memory` (`psi_some_avg10`, `psi_full_avg10`), major page faults (`majflt`), process disk read bytes.
   - **Windows:** `MEMORYSTATUSEX` commit limit/avail (separate from Linux swap); unmeasurable PSI/`majflt`/disk bytes stay `None` / `UNAVAILABLE` (never coerced to `0`).
   - **macOS:** `hw.memsize` + Darwin `memorystatus` pressure level (`1=normal, 2=warn, 4=critical`, `zwaan_admission.h:73,148-149`); unmeasurable Linux PSI/swap stay `None` / `NOT_APPLICABLE`.
3. **Hysteresis, bounds & anti-oscillation:**
   - **Three-band state machine:** `NORMAL -> ELEVATED -> CRITICAL` with distinct **enter** and **exit** thresholds (hysteresis gap >= `20–25%` of reserve / e.g. PSI enter `some>=15 / full>=5`, exit `some<10 / full<3`) plus **dwell timer** (minimum hold window before relaxing a throttle, preventing step-by-step ping-pong).
   - **Bounded monotone actions (shed fast, grow slow):**
     - `NORMAL` (after dwell): allow configured `max_active_seqs`, `prefill_chunk_size`, prefix cache ceiling.
     - `ELEVATED`: freeze new prefix-cache retention, evict unreferenced cached KV blocks, step down `prefill_chunk_size` / admission concurrency (never drop active requests).
     - `CRITICAL`: pause new queue admissions (`429 Retry-After`), aggressively reclaim unreferenced/unpinned blocks, reject unsafe host-spill growth; recover one step at a time once sustained `NORMAL`.
   - **Explicit user settings always win:** Never override explicit `num_ctx`, `n_gpu_layers`, `kv_cache_type`, `threads`, `vram_reserve_mib`, or `ram_reserve`. If an explicit user config breaches safety floors, warn loudly or reject admission fail-closed rather than silently mutating parameters.
   - **No OS mutations:** Never run `sysctl`, `drop_caches`, swappiness, or MGLRU edits.

---

## 9. Z7.6 `nootxlm` Benchmark Protocol Serving Extension Schema

Extends [`docs/benchmarks/nootxlm-matched-comparison-protocol.md`](../benchmarks/nootxlm-matched-comparison-protocol.md) **additively** — **zero second benchmark framework**. The preserved single-request `nootxlm` run sheet (P1–P4, 6 alternating sessions `Z,R,Z,R,Z,R`, `ctx=2048`, `gen=256`, greedy, cold-start median of 3, sustained decode token 33–256 median of 6, peak RSS/VRAM, per-prompt exact match) remains **unchanged**.

### 9.1 Additive JSON Extension (`benchmark.serving_extension`, optional)

```json
{
  "schema_version": "zwaan.nootxlm.serving.v1",
  "workload_kind": "physical_gpu | synthetic_test | hardware_only",
  "status": "PASS | FAIL | NOT_RUN",
  "not_run_reason": null,
  "matched_z6_single_req_gate": {
    "status": "PASS | FAIL | NOT_RUN",
    "baseline_ref": "7b25ce65",
    "model_sha256": "<hex>",
    "decode_span_tok_s_delta_pct": 0.0,
    "prefill_tok_s_delta_pct": 0.0,
    "peak_rss_delta_mib": 0.0,
    "peak_vram_delta_mib": 0.0,
    "logit_parity_ok": true
  },
  "concurrency_matrix": [
    {
      "clients": 1,
      "arrival_pattern": "closed_loop | poisson_rps",
      "target_rps": null,
      "requests_total": 0,
      "requests_completed": 0,
      "requests_rejected_429": 0,
      "requests_cancelled": 0,
      "requests_timed_out_504": 0,
      "requests_failed": 0,
      "throughput_tok_s_total": null,
      "slo_config": {
        "ttft_p95_ms": null,
        "itl_p95_ms": null,
        "e2e_p99_ms": null
      },
      "slo_goodput_req_s": null,
      "slo_goodput_pct": null,
      "ttft_with_queue_ms": { "p50": null, "p95": null, "p99": null },
      "ttft_without_queue_ms": { "p50": null, "p95": null, "p99": null },
      "queue_wait_ms": { "p50": null, "p95": null, "p99": null },
      "itl_ms": { "p50": null, "p95": null, "p99": null },
      "e2e_ms": { "p50": null, "p95": null, "p99": null },
      "prefix_cache": {
        "hits": 0,
        "misses": 0,
        "compatible_hits": 0,
        "reused_tokens": 0,
        "evictions": 0,
        "cow_copies": 0,
        "cow_bytes": 0,
        "lookup_us_mean": null,
        "restore_us_mean": null,
        "amortized_e2e_ratio_vs_cold": null
      },
      "vram_headroom": {
        "measurement_phase": "post_cuda_init",
        "pre_init_free_bytes": null,
        "post_init_free_bytes": null,
        "headroom_delta_bytes": null
      },
      "safety_floors_ref": "benchmark.safety_floors"
    }
  ],
  "sampling_caveat": "Discrete polling outside decode hot path; sub-interval dips may go unobserved."
}
```

### 9.2 Mandatory Honesty & Gate Rules
- **Physical vs synthetic labeling:** Every artifact MUST declare `"workload_kind"`: mock/CI/CPU-fixture runs are tagged `"synthetic_test"` and NEVER mixed into physical GPU throughput tables or cited as roofline claims.
- **`NOT_RUN` rule:** Any unexecuted tier (e.g., `clients=16/32` exceeding laptop VRAM, missing CUDA 12.8/ROCm/MI300X, or unmeasured SLO) MUST emit `"status": "NOT_RUN"` with `"not_run_reason"` and JSON `null` metrics — **never** coerce missing values to `0` or omit failed runs.
- **Matched Z6 single-request regression gate:** Every Z7 serving/scheduler/KV change runs a matched `clients=1` comparison against Z6 baseline (`7b25ce65`, identical model SHA-256, quant, ctx, KV dtype, placement, threads, prompt, sampling) before claiming serving gains.
- **SLO goodput & tail latency:** Report `ttft_with_queue_ms` and `ttft_without_queue_ms` separately, full `p50/p95/p99` ITL and e2e distributions (never mean-only), `429`/`504`/cancelled counts, and `slo_goodput_req_s` (% of total *offered* requests meeting **both** TTFT and ITL SLOs without error/timeout).
- **Zero telemetry / privacy preservation (`#40`):** Keep `zwaan bench --share` strictly local/anonymized (strip paths, usernames, PCI IDs, tokens).
- **Reuses `benchmark.safety_floors`:** References the existing `SafetyFloorTracker` schema (`nootxlm-matched-comparison-protocol.md:201`) verbatim rather than duplicating memory floor fields.

### 9.3 Expert Residency & Domain-Profile Generalization Validation (Backlog — Credit: Benny Labs)

> **Status:** **Backlog validation task for Z7.6** — *not* a scope expansion or immediate implementation order. Does not interrupt active Wave 1–3 workers or parallel `v0.1.0-beta.5` release operations.
> **Attribution:** Suggested by **Benny Labs** (community feedback).

Integrates cleanly into Z7.6 validation using the existing telemetry, routing-ring, and `nootxlm` benchmark infrastructure (zero second benchmark framework, zero unconditional hot-path instrumentation — any extra per-layer/reuse-distance collection MUST remain opt-in/gated off the default decode hot path):

- **Phase-separated hit rates:** Report **prefill** and **decode** expert-cache hit rates separately (never blended into one aggregate rate).
- **Per-layer & expert distributions:** Capture per-layer hit/miss rates and expert-access distributions (skew/concentration across routed experts).
- **Cache dynamics:** Record promotion/eviction counts, reuse distance distribution, and warm-up behavior (cold-start trajectory vs steady state).
- **Cost-benefit accounting:** Measure actual transfer cost (H2D/D2H/PCIe bytes & duration) directly against saved compute — never treat hit rate alone as net speedup.
- **Matched-capacity 4-way comparison:** Under identical cache slot capacity, model, quant, context, threads, and hardware state, compare:
  1. Static pinning
  2. Adaptive caching
  3. Domain-profile initialization (frozen)
  4. Domain-profile initialization + adaptive updates
- **Strict dataset hygiene & generalization:**
  - Profiling prompts and held-out evaluation prompts MUST be **strictly disjoint** (zero evaluation-set leakage; record separate prompt-set digests/SHA-256s).
  - Run both **in-domain** and **out-of-domain** held-out validation splits to measure domain-profile generalization and regression risk under shift.
- **Claim discipline:** Do **not** publish unsupported cartridge performance claims; any unrun configuration or missing hardware/trace remains `NOT_RUN` per §9.2.

---

## 10. Z7.0 Dependency Maintenance & Dependabot Triage (COMPLETED — Phase A `origin/main @ 856dccc`)

> **Status (`2026-12-26`):** Phase A **COMPLETED** post-`v0.1.0-beta.5` barrier: `#86` (`7f8e7aa`), `#88` (`06d453c`), `#87` (`b6ec6f7`, `xcode-27` fallback `51932470496`), and `#85` (`856dccc`, normal `macos-15` `19/19` green) all merged via normal `--rebase`; `0` stale remote `dependabot/*` branches remain on `origin`. Historical triage inventory preserved below.
> **Invariants preserved:** `47` `T zwaan_*` public C ABI symbols, `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, zero new GGML patches *(pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch` remains `INTERIM_RETAINED` in CI/release CPU builds and `scripts/build_backend.sh:162` under `D-04`/`Z10B-40`)*, zero weakened CI gates.

### 10.1 Open Dependabot PR Inventory (`4` PRs, all `MERGEABLE` / `BEHIND` `main`)

| PR | Dependency & Delta | Ecosystem / File | Update Type | Security Relevance | Risk | Overlap / CI Evidence (`2026-12-24` runs, stale) |
|---|---|---|---|---|---|---|
| `#88` | `dorny/paths-filter` `3.0.4 -> 4.0.3` | GH Actions (`.github/workflows/ci.yml`) | **Major** (`v4.0.0` switches runtime to `node24`) | References `GHSA-7hc6-8hq5-9q2m` (escapes multi-line filenames in `list-files` shell/csv output); note `v3.0.4` already backported it and `ci.yml:54` does not use `list-files` | **Low-Medium** (Major / Node24) | `18/18` checks PASS (stale). Unique file. |
| `#86` | `taiki-e/install-action` `2.91.3 -> 2.91.6` (branch name `2.91.5`; upstream `2.91.8` noted in body) | GH Actions (`.github/workflows/nightly.yml`) | Patch | None (installs `cargo-audit`, `cargo-deny`) | **Lowest** | `18/18` checks PASS (stale). Unique file. |
| `#87` | `libc` `0.2.191 -> 0.2.192` | Cargo (`rust/Cargo.lock`) | Patch (contains upstream breaking Linux-GNU `CLONE_CLEAR_SIGHAND` / `CLONE_INTO_CGROUP` -> `c_ulonglong` change; **`0` hits** in `rust/`) | None | **Low** | Overlaps `rust/Cargo.lock` with `#85`. `23` checks: Linux/Windows/macOS-arm64 PASS; `macos-x86_64` `CANCELLED` -> `macos-ci-gate` FAIL (parity `SKIPPED`). |
| `#85` | `tokio` `1.54.2 -> 1.55.0` | Cargo (`rust/Cargo.lock`) | Minor (core async / HTTP / SSE / scheduler runtime) | None; deprecates `tokio::io::simplex` (`0` hits in `rust/`). Body notes `parking_lot 0.13` raises MSRV to `1.95` (`0` direct hits in `rust/`; local `rustc 1.100.1`, CI `stable`, no `rust-version` pinned in `rust/Cargo.toml`). | **Medium** (runtime + lockfile duplication + cache churn) | Overlaps `rust/Cargo.lock` with `#87`. Adds `windows-link 0.101.0` alongside `0.2.1` (first multi-version crate duplicate over `origin/main`'s `148/148` unique; allowed by `rust/deny.toml` `multiple-versions = "allow"`). Invalidates `Swatinem/rust-cache` lockfile key. `23` checks: Linux PASS; `macos-arm64` `CANCELLED` -> `macos-ci-gate` FAIL; `windows-ci` FAIL at `golden_fixtures.rs:89:32` (`auto_memory_config_resolves_once_before_backend_argv_and_rejects_impossible_ram` — matches known NTFS non-sparse flake Issue `#81`, not a Tokio compile error). |

### 10.2 Superseded / Stale Remote `dependabot/*` Branches (`7` branches)

Corresponding PRs were closed unmerged (`#3`, `#5`, `#6`, `#7`, `#8`, `#10`, `#12`); target versions are already present on `origin/main`:
- Cargo: `dependabot/cargo/rust/{libloading-0.9.1,reqwest-0.13.5,tracing-0.1.45,tracing-subscriber-0.3.24}`
- GH Actions: `dependabot/github_actions/actions/{dependency-review-action-5.0.1,download-artifact-8.0.2,setup-python-7.1.0}`

### 10.3 Multi-Ecosystem Audit Summary (`origin/main @ 293fc970`)

- **Cargo (`rust/Cargo.lock`):** `148` packages, `148` unique, `0` multi-version duplicates; `0` open GitHub Dependabot alerts. Most recent `nightly.yml` (`51764170541`, `2026-12-25`, `4ba69c22`) passed `rust-security-audit` (`cargo-audit` + `cargo-deny`), `rocm-compile-only`, and `native-loader-sanitizers`. `rust/deny.toml` enforces SPDX license allowlist, `wildcards = "deny"`, and crates.io-only sources.
- **Python (`pyproject.toml`):** Runtime `dependencies = []` (stdlib-only, `requires-python >= 3.10`), `dev = ["pytest", "ruff"]`, `cuda` extra (`0.1.0b4`) is release-owned. `0` open pip Dependabot PRs.
- **GitHub Actions:** All `14` unique actions are SHA-pinned across workflows. Zero open PRs modify release workflows (`publish-pypi.yml`, `release-*.yml`).
- **Native C++ / GGML / Docker:** `LLAMA_CPP_REV = 1579b02545274244eb159d204218d8dfab37baf0` remains frozen (`47` ABI, `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, zero new GGML patches; pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch` remains `INTERIM_RETAINED` in CI/release CPU builds and `scripts/build_backend.sh:162` under `D-04`/`Z10B-40`). `docker/Dockerfile.cuda` pins `12.6.3` while release CI builds `12.8.0`.

### 10.4 Recommended Post-Barrier Merge Order & Deferred Updates

1. **`PR #86`** (`taiki-e/install-action`, `nightly.yml`) — rebase onto updated `main`, confirm green CI, normal rebase-merge (optionally follow up to `2.91.8` in later scheduled cycle).
2. **`PR #88`** (`dorny/paths-filter` v4 / `node24`, `ci.yml`) — rebase, confirm `changes` job (`reference_patch` / `docs_only`) and full `ci-gate` pass under `node24`, normal rebase-merge.
3. **`PR #87`** (`libc 0.2.192`, `rust/Cargo.lock`) — rebase, confirm Linux + Windows + macOS ARM64/x86_64 + cross-platform parity + `47` ABI / `ZERO_LIBLLAMA` / `ZERO_LIBGOMP` + `cargo-audit`/`cargo-deny`, normal rebase-merge.
4. **`PR #85`** (`tokio 1.55.0`, `rust/Cargo.lock`) — rebase **after `#87`** (resolve `Cargo.lock` overlap cleanly), verify `windows-link` dual-version license/`cargo-deny` check, clean Windows CI (watch for Issue `#81` flake — never weaken tests), clean macOS ARM64/x86_64 CI, and Linux native wheel/independence CI, normal rebase-merge.
5. **Cleanup:** Prune the `7` superseded remote `dependabot/*` branches once the merge barrier lifts.

**Deferred updates (NOT in this PR batch):**
- `LLAMA_CPP_REV` GGML substrate bump (frozen under zero-patch contract).
- `docker/Dockerfile.cuda` `12.6.3 -> 12.8.0` alignment (evaluate alongside release/packaging maintenance).
- Explicit `rust-version` MSRV pin in `rust/Cargo.toml` (add with deliberate compatibility policy rather than inside a Dependabot lockfile bump).
- Any modifications to `publish-pypi.yml`, `release-*.yml`, or release-owned version files.

---

## 11. Queued Master Roadmap Extension — Z10: Global Architecture Consolidation & Adaptive Optimization

> **Status (`2026-12-26`):** **Recorded in canonical [`docs/roadmap/post-alpha-backlog.md`](../roadmap/post-alpha-backlog.md) — QUEUED ONLY, DO NOT start Z10 without explicit user approval.**

### Canonical Sprint Order

1. **Z7** — Production Serving & Adaptive Runtime
2. **Z8** — Model & Format Expansion
3. **Z9** — Multi-GPU & Distributed Execution
4. **Z10** — Global Architecture Consolidation & Adaptive Optimization
5. **Final** — Matched Competitive Validation

### Z10 Scope (Z10.0–Z10.6)

- **Z10.0 — Complete Architecture Mapping:**
  - Generate a complete architecture map of the integrated system as *actually implemented* (never the intended design).
  - Map module dependencies, ownership, execution paths, memory lifecycles, synchronization boundaries, and hardware resource flows.
  - Identify duplicated responsibilities, competing control loops, unnecessary abstraction layers, and architectural bottlenecks.
- **Z10.1 — Comprehensive Algorithm Audit:**
  - Review every performance-critical algorithm introduced across Z0–Z9 (time/space complexity, data movement, numerical stability, scalability, hardware suitability).
  - Compare existing algorithms against credible alternatives using matched benchmarks.
  - Audit heuristics, thresholds, fallback paths, scheduling policies, cache policies, placement strategies, and admission decisions; identify obsolete early-sprint assumptions.
- **Z10.2 — Architectural Simplification:**
  - Remove demonstrably redundant, obsolete, or counterproductive algorithms; consolidate overlapping implementations where correctness and hardware coverage permit.
  - Eliminate unnecessary allocations, copies, synchronization, and abstraction overhead while preserving necessary hardware-specific fallback paths.
  - Require correctness and regression evidence before removing any implementation; prefer simpler implementations when performance and correctness are equivalent.
- **Z10.3 — Hardware-Adaptive Kernels & Autotuning:**
  - Audit CPU, CUDA, Metal, and other supported backend kernels; implement capability-aware kernel selection based on topology, ISA, tensor shapes, quantization, batch size, context length, and measured execution characteristics.
  - Evaluate kernel fusion, tiling, vectorization, launch overhead, memory coalescing, and asynchronous execution.
  - Introduce bounded autotuning with reproducible, hardware-specific tuning profiles; account for tuning overhead and invalidate profiles when relevant hardware, software, or model characteristics change.
  - Maintain safe fallback implementations and numerical quality guarantees.
- **Z10.4 — Global Resource Optimization:**
  - Optimize CPU, GPU, RAM, VRAM, storage, and interconnect utilization jointly; analyze the complete token execution critical path.
  - Minimize unnecessary data movement and synchronization; improve compute/transfer overlap and heterogeneous execution.
  - Optimize expert residency, KV management, prefill, decode, and distributed execution as an integrated system.
- **Z10.5 — Adaptive Control Consolidation:**
  - Reconcile adaptive policies across placement, scheduler, KV cache, expert cache, kernel dispatch, and multi-device execution.
  - Detect conflicting decisions, oscillation, duplicated telemetry, and unstable feedback loops; establish consistent resource ownership, safety floors, hysteresis, and policy priorities.
  - Avoid introducing centralized hot-path bottlenecks; optimize for workload-specific objectives (latency, throughput, memory safety, energy efficiency, serving goodput).
- **Z10.6 — Final Optimization & Validation:**
  - Run matched before/after benchmarks for all significant changes; validate numerical correctness, long-running stability, resource safety, and cross-platform compatibility.
  - Evaluate single-request decode, prefill, concurrent serving, long-context workloads, and distributed inference.
  - Revisit previously unmet stretch targets, including `40+` decode tok/s and `500+` prefill tok/s on the reference `4 GB` GPU host, without sacrificing correctness or safety.
  - Preserve public ABI and native-runtime independence contracts unless explicitly authorized otherwise.
  - Produce a final architecture map, algorithm inventory, optimization report, and reproducible benchmark provenance.

---

## 12. Permanent External Hardware & Architecture Validation Gate

> **Status (`2026-12-26`):** Recorded canonically in [`docs/roadmap/release-strategy-v3.md §5`](../roadmap/release-strategy-v3.md#5-permanent-external-hardware--architecture-validation-gate-pre-release--stable) and cross-referenced in [`docs/roadmap/post-alpha-backlog.md`](../roadmap/post-alpha-backlog.md) (reusable Colab notebooks over published packages/immutable RCs, dynamic HW discovery, Dense/MoE/Hybrid/Recurrent/PLE matrix, `nootxlm` protocol reuse, explicit `NOT_TESTED` for absent hardware, strict CI isolation from Colab availability). Not part of Z7 implementation scope.
