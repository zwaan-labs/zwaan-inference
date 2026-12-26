# Z10-A.4 — RFC: Bounded, Reproducible Autotuning Framework

- **Status:** Draft RFC (`Z10-A` research track — **NO production code edits**)
- **Base commit:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`wt-zwaan-z10a-research`)
- **Hard invariants:** Frozen `47` `T zwaan_*` C ABI symbols · `ZERO_LIBLLAMA` · `ZERO_LIBGOMP` · unpatched CUDA/local Z6–Z7 GGML `1579b02` (CPU CI/release + `scripts/build_backend.sh:162` apply `engine/patches/ggml-cpu-q40-repack-pr33386.patch`) · **explicit user settings always override tuned profiles** · **zero quality regression allowed**.
- **Scope:** Reuses existing `rust/crates/zwaan-core/src/hw_discovery/*`, `rust/crates/zwaan-core/src/planner/candidates.rs`, `rust/crates/zwaan-cli/src/tuner/*`, and `engine/include_internal/zwaan_adaptive_exec.h` — **no second planner or duplicate benchmark framework**.

---

## 1. Design Philosophy & Precedence Hierarchy

Autotuning exists solely to pick **bounded, measurable winner points inside a safe pre-validated search space** when analytical cost models carry high uncertainty (e.g., `poll=0` vs `5` on flat CPUs, `threads=phys` vs `phys+1..logical`, `GRAPH_OPT` on `>=64`-SM GPUs, `prefill_chunk_size`, `op_offload` margin, `MMQ` vs `cuBLAS` threshold, `ExpertCache` hysteresis/cooldown). It MUST **never**:
- Block `zwaand` startup indefinitely or exhaust RAM/VRAM/thermal headroom.
- Tune silently over broken/unvalidated kernels or skip numerical quality checks.
- Mix results across incompatible drivers, CUDA/ROCm minors, GGML commits, or model quants.

**Strict Precedence Order (highest → lowest):**
1. **Explicit user override** (CLI flag > env var > user config file) — *immutable; fail closed if infeasible*
2. **Safety & quality hard gates** (memory floors, `FA` requirement for quant V, `hd <= 256` for auto `q8_0`, parity gate)
3. **Valid cached autotune profile** (`zwaan.autotune.profile.v1`, fingerprint + compat + TTL verified)
4. **Fresh bounded autotune run** (only when explicitly enabled via `--autotune` or background opt-in)
5. **Deterministic canonical analytical fallback** (`planner::plan_native_placement` + `zwaan_adaptive_exec.h` analytical defaults)

---

## 2. Lifecycle State Machine

```mermaid
flowchart TD
    START["Load Request (Model + Workload + User Flags)"]
    OV{"Explicit User Flags Cover Tunables?"}
    FP["Compute Full SHA-256 Hardware + Model + Runtime Key"]
    CACHE{"Cache Hit? (Schema + Driver + GGML + TTL OK)"}
    USE["Apply Cached Profile + Re-check Live Safety Floors"]
    OPT{"Autotune Enabled & Budget/Thermal/RAM Safe?"}
    TUNE["Run Bounded Search (Micro-probe -> Candidate Sweep -> Winner Verify)"]
    QG{"Quality & Parity Guardrail PASS?"}
    SAVE["Atomic Write Profile (tmp + fsync + rename)"]
    FALL["Deterministic Analytical Fallback (Reason Logged)"]

    START --> OV
    OV -->|"All explicit"| FALL
    OV -->|"Auto knobs remain"| FP
    FP --> CACHE
    CACHE -->|"Valid"| USE
    CACHE -->|"Miss / Stale / Corrupt"| OPT
    OPT -->|"No / Pressure / Hot"| FALL
    OPT -->|"Yes"| TUNE
    TUNE --> QG
    QG -->|"PASS"| SAVE
    SAVE --> USE
    QG -->|"FAIL / Timeout / Throttle"| FALL
```

---

## 3. The 10 Mandatory Autotuning Requirements

### Req 1 — Hardware Fingerprint
- **Current gap (`6c909ff7`):** `hw_discovery::compute_hardware_fingerprint()` (`hw_discovery/mod.rs:687-726`) uses **64-bit FNV-1a** over OS, CPU brand, core counts, NUMA, `isa.summary_tag()`, `4 GiB`-bucketed RAM, and **first GPU only** (`backend`, vendor/device, `512 MiB`-bucketed VRAM, PCIe max speed/width, `uma`). It omits L3 cache, hybrid P/E counts, multi-GPU set, **driver version**, power/AC mode, and execution-verified `lied_mask`.
- **RFC requirement:** Replace profile key hash with **SHA-256** (canonical sorted JSON serialization, zero home paths/PCI PII in shareable exports) over:
  - `os`, `arch`, `cpu_brand_norm`, `physical_cores`, `logical_cores`, `p_core_count`, `e_core_count`, `numa_nodes`, `l1d/l2/l3_kib`, `isa_exec_verified_mask`, `cpuid_lied_mask`
  - `ram_total_bucket_gib` (`4 GiB` bucket; never key on transient `ram_available` — live floors handle headroom!)
  - All usable GPUs sorted by index: `backend`, `vendor_id`, `device_id`, `compute_cap_or_gfx_arch`, `sm_count`, `vram_total_bucket_mib` (`512 MiB`), `is_unified_memory`, `pcie_effective_speed_gts`, `pcie_effective_width`
  - `storage_class` (`nvme` / `sata_ssd` / `rotational` / `unknown`, affects PLE tuning only)
  - `power_profile` (`ac_perf` / `ac_balanced` / `battery` / `unknown` — **battery profiles never overwrite AC profiles!**)

### Req 2 — Model & Workload Fingerprint
- **Model identity:** Reuse Z7.2's strict separation (`z7-final-report/REPORT.md:71`):
  - `model_sha256`: real full-content SHA-256 when available (`<= 64 MiB` or explicitly hashed), else `sampled-fp-v1:<hex>` (from `zwaan_gguf_digest.cpp`, never mixed!).
  - Structural invariants (enabling safe **archetype sharing** when model bytes change across minor checkpoints *only* if flagged `match_mode: "structural"`): `arch_family`, `n_layers`, `n_embd`, `n_ff`, `n_head`, `n_head_kv`, `head_dim_max`, `n_vocab`, `n_experts`, `n_experts_used`, `is_hybrid_recurrent`, `has_swa`, `has_ple`, `quant_mix_digest` (sorted tensor type histogram, e.g. `Q4_0`/`Q4_K`/`Q6_K`/`Q2_K`).
- **Workload bucket** (coarse buckets prevent cache explosion):
  - `task_phase`: `decode_single` | `prefill_heavy` | `serving_multi`
  - `ctx_bucket`: `<=512`, `<=2048`, `<=8192`, `<=32768`, `>32768`
  - `batch_bucket`: `1`, `2-4`, `5-16`, `17-64`, `>64`
  - `kv_type` (`f16`, `q8_0`, `q4_0`), `flash_attn` (`on`/`off`/`auto`), `paged_kv` (`bool`), `quality_mode` (`exact`/`balanced_kv`/`strict_f32_acc`)

### Req 3 — Bounded Search Budget
No unconstrained Cartesian grid search! Every autotune tier enforces **four hard caps simultaneously**:

| Tier | Max Wall-Clock | Max Candidates Evaluated | Timing Per Candidate | Memory Overhead Cap | Allowed Tunable Knobs |
|---|---:|---:|---:|---:|---|
| **T0 — Micro-Probe** (optional runtime) | **`<= 250 ms`** | `1` (H2D/D2H/DDR/latency) | `1` warmup + `3–5` samples (`<= 150 ms` PCIe, `<= 100 ms` DDR) | `<= 256 MiB` RAM (≤12.5% avail), `<= 32 MiB` VRAM | Feed `zwaan_adaptive_exec.h` & planner (`#29`) |
| **T1 — Quick Profile** (`--autotune=quick`) | **`<= 5 s`** | **`<= 6` configs** | `1` warmup + `2` timed short runs (`16–32` gen toks) | Zero swap delta allowed; obey `SafetyFloorTracker` | `threads ∈ {phys, opt_ddr}`, `poll ∈ {0, 5}`, `prefill_chunk` (2 pts), `op_offload_margin` |
| **T2 — Deep Profile** (`--autotune=deep`, offline CLI only) | **`<= 60 s`** (hard abort!) | **`<= 16` configs** | `1` warmup + `3` alternating `A/B` runs (`64–128` gen toks) | Same + thermal cool-down gate (abort if `>30 s` waiting) | T1 + `GRAPH_OPT` (if `n_SM >= 64`), `FORCE_MMQ` vs `auto`, `enable_mixed_batch`, `ExpertCache` `(hyst, cooldown)` |

- **Coordinate descent / prioritized pruning:** Order candidates by analytical planner rank (`planner/candidates.rs`), evaluate **baseline anchor first**, prune any candidate `> 15%` worse than current best or breaching any safety floor immediately.
- **Minimum win hysteresis:** Promote a non-default tuned knob **only** if median improvement beats `max(3.0%, 2.0 * max_rel_iqr)` over the deterministic default — eliminating noise-driven churn (consistent with `zwaan_adaptive_exec.h:158-166`).

### Req 4 — Deterministic Fallback
Whenever autotuning cannot complete cleanly, the engine **must** return the identical deterministic canonical plan produced by `plan_native_placement` + default micro-kernel settings (`poll=5` or `0` if SMT-oversub, `GRAPH_OPT=OFF`, `CPU_REPACK=OFF`, `FA=ON`, `f16` KV):
- Trigger conditions: cache miss with autotune disabled, wall-clock budget exceeded, `SafetyFloorTracker` `ELEVATED`/`CRITICAL`, D3cold GPU, thermal throttle during all retries, corrupt profile file, driver mismatch, or quality guardrail failure.
- Fallback emits structured `tune_status: "fallback"` + `fallback_reason` enum (never silently swallows errors or leaves partial/half-tuned context state).

### Req 5 — Startup Cost Limits
- **`zwaand` serving default:** **Zero blocking autotuning** on startup (`--autotune=off` by default; `T0` micro-probe runs *only* if no cached profile exists and `op_offload == Auto` with CPU MoE experts, capped `<= 250 ms`!).
- **Single-shot CLI (`zwaan run` / `zwaan bench`):** Do not run `T1`/`T2` automatically (a `5–60 s` startup penalty ruins short prompts and skews `nootxlm` cold-start measurements!). Require explicit `--autotune` / `zwaan tune` command; `zwaan bench` records `autotune_profile_id` in run-sheet header so matched runs remain comparable.
- **Background tuning (future Z10+ option):** Only during idle windows with zero active HTTP requests and `ac_perf` power state; swap-in profile atomically between requests (never mutate mid-sequence).

### Req 6 — Cache Invalidation
- **Storage path:** Platform cache dir (`$XDG_CACHE_HOME/zwaan/autotune/`, `%LOCALAPPDATA%\zwaan\autotune\`, `~/Library/Caches/zwaan/autotune/`), one file per `profile_key_sha256.json` + atomic write (`write tmp -> fsync -> rename`).
- **Mandatory invalidation triggers:**
  1. `schema_version` mismatch (currently `"zwaan.autotune.profile.v1"` — drop cleanly, do not attempt lossy downgrade).
  2. Any change in Req 1 hardware fingerprint, Req 2 model/workload key, or Req 7 driver/runtime/GGML/ISA-plugin hash.
  3. **TTL expiry:** `30 days` default (configurable); also soft-invalidate if live telemetry shows steady-state perf drifting **`> 20%` worse** than recorded `baseline_tok_s` across `>= 3` consecutive clean (non-throttled, non-pressure) runs (`drift_revalidation_needed = true`).
  4. **Corruption / truncation / schema fail:** Quarantine (`rename` to `.bad`) or unlink, log warning, fall back cleanly (Req 4).

### Req 7 — Driver & Runtime Compatibility
A profile MUST embed and strictly match ALL of the following before loading:
- `zwaan_version` (SemVer) + `zwaan_abi_version` (`1u`) + `abi_symbols_sha256`
- `ggml_commit_sha` (e.g. `1579b02545274244eb159d204218d8dfab37baf0`)
- `cpu_plugin_variant` (`icelake`/`alderlake`/`haswell`/`arm64`/etc.) + `cpu_plugin_sha256` (first 16 hex or full) + `openmp_enabled` (`false`)
- `gpu_backend` (`cuda`/`rocm`/`vulkan`/`metal`/`none`)
- `gpu_driver_version` (e.g. CUDA `620.85.02`, AMDGPU mod version, Vulkan ICD version, macOS build)
- `gpu_runtime_version` (e.g. CUDA runtime **`12.8` vs `13.5.79`** — critical because Z6 local runs used `13.5.79` while CI ships `12.8`!)
- `compiler_crt_tag` (e.g. `gcc-16.2-libstdc++` vs `msvc-19.x` — protects `#69 L6` MSVC `expf` divergence!)
- Any mismatch rejects the profile with `reason: "runtime_compat_mismatch:<field>"` and falls back cleanly.

### Req 8 — Thermal Stability
Reference evidence (`z67_matched_main.jsonl:3`, `z67_t8_pp512_ab.jsonl`): `i5-11300H` hit `93–98 °C` during clean Z6.7 Gemma runs, and a single `97 °C` spike tanked decode from `33.11 → 22.12 tok/s` (`p99 = 597.6 ms`!). Thermal blindness **completely invalidates** autotuning!
- **Pre-tune gate:** Read CPU package temp (`zwaan_platform.h:816-861`: `coretemp`/`k10temp`/`zenpower`/`x86_pkg_temp`) and GPU temp/clocks/power via NVML/sysfs. Wait up to `30 s` if `cpu_temp > 75 °C` or `gpu_temp > 72 °C` before starting `T1`/`T2`; if sensor unavailable (`-1.0`), record `thermal_verified: false` and widen win margin from `3%` to `6%`.
- **In-tune throttle detection:** Flag any candidate sample as `thermally_tainted = true` if: (a) CPU hits `>= 92.0 °C` (matching `zwaan_qwen2_eval.cpp:224-225` and `zwaan_adaptive_exec.h:421-422` hysteresis `>= 92.0 °C` / `< 80.0 °C`), (b) GPU clocks drop `> 10%` below boost/baseline or NVML reports thermal/power throttle bit, or (c) `cpu_temp_end - cpu_temp_start` climbs disproportionately relative to paired baseline.
- **Mitigation:** Alternate candidate evaluation order (`A, B, B, A` — matching `nootxlm` drift symmetry!), discard tainted samples (max `1` retry after cool-down); if `>= 2` retries taint, abort tuning and fall back deterministically (Req 4).

### Req 9 — User Override & Explainability
- **CLI / env controls:**
  - `--no-autotune` / `ZWAAN_AUTOTUNE=0`: bypass cache lookup and probing completely (100% deterministic analytical path).
  - `--autotune=quick|deep` / `zwaan tune`: run bounded tuning and persist profile.
  - `--autotune-profile <path>`: load explicit pinned profile (still checks Req 7 compat + Req 10 quality tag; fails closed on mismatch!).
  - `--autotune-reset`: delete cached profile matching current hardware/model key.
- **Per-knob override isolation:** If user passes explicit `--threads 4`, tuning MUST hold `threads=4` fixed while optionally tuning unpinned knobs (`prefill_chunk`, etc.) — **never overwrite an explicit flag**.
- **Explainability output:** Surface `"autotune": { "status", "source": "user_override|cached_profile|fresh_tune|analytical_fallback", "profile_key", "fallback_reason", "winning_delta_pct", "thermal_verified" }` in `plan --json`, `bench --share --json`, and `zwaand` `/api/status` (scrubbing paths/PCI PII per `#40`).

### Req 10 — Quality Guardrails (Non-Negotiable Fail-Closed Gate)
**Performance wins NEVER justify silent numerical degradation.** Every candidate changing compute path, kernel flags, KV dtype, graph optimization, accumulation precision, or quantization mode MUST pass the guardrail tier matching its risk class *before* promotion:

| Change Risk Class | Example Tunables | Mandatory Quality Gate (vs Baseline Anchor) | Failure Action |
|---|---|---|---|
| **Class 0 — Scheduling / Thread / Poll only** | `threads`, `poll`, `prefill_chunk`, `affinity` | `n_pos=1` single-token sanity + `n_pos=16` greedy match; expect **`max_abs = 0.0`, `cos = 1.0`, `kl = 0.0`** (verified for Z6.7 `T0` vs `TP` across all 6 models, `z67_parity.jsonl`) | Reject candidate (`quality_parity_fail`) |
| **Class 1 — Graph / Stream / Launch Order** | `GRAPH_OPT`, `enable_mixed_batch`, `FORCE_MMQ`/`FORCE_CUBLAS` | `n_pos=16` TF logits: **`0` NaN/Inf**, `cos >= 0.9999`, `kl_mean <= 0.001`, `top1 >= 0.99`, `top5_overlap >= 4.9/5` (allows minor FP16 reduction reordering; catches broken kernels!) | Reject candidate; keep baseline |
| **Class 2 — Precision / Repack / KV Codec** | `CPU_REPACK`, `q8_0` KV, `fattn` accum mode | Multi-pos TF (`4×512`, `32` pos): **`0` NaN/Inf**, `cos >= 0.995` (repack reference `0.999072, kl=0.000392`, `REPORT.md:155`; Qwen3.5 `q8_0` `0.999772, kl=0.001101`, `REPORT.md:177`), `kl_mean <= 0.025`, `PPL delta <= +4.0%`, `top1 >= 0.90` + **`1.5K` needle PASS** (blocks `Q4_0` KV on 0.5B where needle FAILS & PPL jumps `+74.8%`, `G3P_FINAL_REPORT.md:244`!) | Reject candidate; **never** auto-promote `q4_0` KV or wide-head `hd > 256` `q8_0` |
| **Sanitizer / Memory Safety (CI/offline)** | Any new Lane B/C kernel | `ASan+UBSan+LSan` 0 errors + `compute-sanitizer --tool memcheck/racecheck` 0 errors (`initcheck` tracked separately under `#36` without suppression) | Block promotion from Lane B to Lane C/main |

---

## 4. Profile JSON Schema (`zwaan.autotune.profile.v1`)

```json
{
  "schema_version": "zwaan.autotune.profile.v1",
  "example_only": true,
  "profile_key_sha256": "<64-hex>",
  "created_at_utc": "<iso8601-utc>",
  "expires_at_utc": "<iso8601-utc>",
  "hardware_fingerprint": {
    "sha256": "<64-hex>",
    "os": "linux",
    "arch": "x86_64",
    "cpu_physical": 4,
    "cpu_logical": 8,
    "l3_kib": "<l3-kib>",
    "isa_verified_mask": "<hex-mask>",
    "power_profile": "ac_perf",
    "ram_total_bucket_gib": 32,
    "gpus": [{ "backend": "cuda", "vendor": "0x10de", "device": "<pci-dev-id>", "sm": "8.6", "sms": 20, "vram_bucket_mib": 4096, "uma": false, "pcie_gts": 8, "pcie_width": 4 }]
  },
  "runtime_compat": {
    "zwaan_version": "0.1.0-beta.5",
    "abi_version": 1,
    "ggml_commit_sha": "1579b02545274244eb159d204218d8dfab37baf0",
    "cpu_plugin_variant": "icelake",
    "openmp_enabled": false,
    "gpu_driver_version": "620.85.02",
    "gpu_runtime_version": "13.5.79",
    "compiler_crt_tag": "gcc-16.2-libstdc++"
  },
  "model_workload_key": {
    "model_id_basis": "verified_sha256 | sampled_fp_v1 | structural",
    "model_digest": "<64-hex-or-sampled-fp>",
    "arch_family": "gemma4_moe",
    "ctx_bucket": 2048,
    "batch_bucket": "1",
    "kv_type": "f16",
    "flash_attn": true,
    "quality_mode": "exact"
  },
  "search_summary": {
    "tier": "T1_quick",
    "elapsed_ms": "<ms>",
    "candidates_evaluated": "<1..6>",
    "candidates_pruned": "<int>",
    "thermal_verified": true,
    "thermally_tainted_discarded": 0,
    "baseline_tok_s": "<measured>",
    "winner_tok_s": "<measured>",
    "rel_iqr": "<float>",
    "delta_pct": "<float>"
  },
  "selected_knobs": {
    "decode_threads": 4,
    "batch_threads": 4,
    "threadpool_poll": 5,
    "pin_decode_p_cores": true,
    "prefill_chunk_tokens": 256,
    "graph_opt": false,
    "op_offload_margin": 0.06
  },
  "quality_guardrail": {
    "risk_class": "class_0",
    "passed": true,
    "nan_inf_count": 0,
    "max_abs": 0.0,
    "cosine_min": 1.0,
    "kl_mean": 0.0,
    "ppl_delta_pct": null,
    "needle_status": "NOT_APPLICABLE"
  }
}
```

---

## 5. Phased Implementation Plan (`0` ABI Changes)

1. **Phase 1 — Fingerprinting & Schema (`zwaan-core`):** Upgrade `compute_hardware_fingerprint` with SHA-256 + full driver/runtime/multi-GPU/power tuple; add `AutotuneProfile` serde schema, atomic cache read/write, corruption quarantine, and invalidation tests (pure Rust unit tests, 0 GPU needed).
2. **Phase 2 — Unified T0 Probe (`#29`):** Expand `zwaan_adaptive_exec.h` with D2H + pageable + 4 KiB latency + L3-scaled DDR sweep (`<= 250 ms`), keeping UMA skip & D3cold guards.
3. **Phase 3 — Bounded T1/T2 Runner (`zwaan-cli/src/tuner/`):** Wire alternating `A/B` execution, thermal wait/taint rejection (`hwmon`/NVML), Class 0/1/2 quality gates, and `SafetyFloorTracker` abort inside `zwaan tune` + `--autotune=quick`.
4. **Phase 4 — Cross-Tier Validation:** Test synthetic invalidation/fallback/override/thermal-taint matrices on CI + physical SM86 runs (`Gemma-4-26B`, `Qwen4-35B-A3B`, `OLMoE`, `Qwen2.5-0.5B`) and `[NOT_RUN]`-labeled external hardware tiers (Metal/Vulkan/ROCm/Win11 hybrid/SM80-90).
