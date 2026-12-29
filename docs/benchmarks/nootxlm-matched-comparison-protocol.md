# Zwaan Matched Comparison Protocol (`nootxlm`, Apache-2.0 Attributed Copy)

> **Attribution & License Permission:** Contributed by **`nootxlm`** in the Hugging Face forum discussion ([post #6](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039/6), full protocol & run sheet in [post #12](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039/12)).
>
> **Explicit Permission Granted:** In [post #14](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039/14) (`2026-12-19T23:09:39Z`), `nootxlm` explicitly permitted including an attributed copy of this protocol in this Apache-2.0 repository with the original run sheet preserved unchanged.
>
> **Independent Reproduction Commitment:** `nootxlm` also committed to performing an independent second-reader reproduction run once the comparison infrastructure is ready, fulfilling the protocol's self-check criterion.

The sections below preserve `nootxlm`'s original protocol and run sheet verbatim. Optional Zwaan-specific instrumentation extensions are isolated at the end under [Optional Zwaan Extensions](#optional-zwaan-extensions-additive--do-not-replace-the-run-sheet) so tables remain directly comparable across readers.

---

# Zwaan — a matched comparison protocol for a 4 GB laptop GPU

One question: on the same laptop, with the same model file and the same
prompts, how do two inference engines compare — and where they differ, how
exactly? The protocol holds every input fixed except the engine, so a
difference in the results can only come from the engine or from the
machine's state, and the machine's state is controlled and recorded.

The two engines are named Engine Z (the engine under discussion) and
Engine R (a reference engine the reader already trusts on this machine).
The protocol is written for a laptop GPU with 4 GB of video memory; the
model must be one both engines can load within that budget.

## Fixed inputs

**Model bytes.** One model file, used by both engines, byte for byte.
Before the first run, record the file name, its size in bytes, and its
SHA-256 hash in the run sheet header. If an engine needs the model in a
different container format, that conversion is a different comparison and
is reported as one; a converted file is never described as the same bytes.

**Prompts.** The four prompts below, saved as a plain text file, one
prompt per line-block separated by a line containing only `%%%`, and fed
to both engines from that file, never retyped.

- P1: `What is the capital of Norway, and which sea lies to its west?`
- P2: `A shop sells notebooks in packs of 6 for 4 dollars a pack. A school
  needs 100 notebooks and has 60 dollars. Can it buy enough, and if not,
  how many notebooks can it buy? Show the working in three short lines.`
- P3: `Summarise in two sentences: The town council voted on Tuesday to
  repair the harbour wall before winter. The work is expected to take six
  weeks and will close the lower path. Fishermen will use the upper dock
  while the repairs last. The council said the cost will be met from the
  reserve fund, and a second vote will decide whether to repaint the
  lighthouse in spring.`
- P4: the text of P3 repeated 12 times end to end, joined by a single
  space, followed by ` In one sentence, what will the second vote
  decide?` (P4 is the long-context prompt; it is built by this rule, not
  pasted, so every reader builds the same prompt.)

**Settings, identical for both engines.** Greedy decoding (temperature 0,
top-p 1, top-k off where the engine exposes them); at most 256 new tokens
per prompt; context length set to 2048 tokens; batch size 1; the same
stop rule (end-of-turn marker or the token cap, whichever comes first).
Where an engine exposes a seed, it is set to 0. Any setting an engine
cannot match is written in the run sheet before the runs begin, not
discovered afterwards.

## Machine state

- The laptop is plugged in, on its high-performance power mode, and no
other program is using the GPU: before each session, `nvidia-smi` must
show no process other than the desktop basics, and the reading is noted
in the run sheet.
- Six sessions in total. The starting engine alternates — Z, R, Z, R, Z,
R — and the second engine runs after the first finishes, in the same
session. Alternating the order keeps a slow drift in the machine's
state from landing on one engine every time.
- Between engines within a session, the engine process is fully closed
and `nvidia-smi` shows video memory back at its idle reading before the
next engine starts.

## Measures, each defined exactly

**Cold start.** At the start of each session, for the engine that runs
first: reboot the laptop, wait 60 seconds after the desktop appears,
start the engine, load the model, and submit P1. Cold start is the
wall-clock time from the moment the engine process is started to the
moment the first generated token of P1 is produced, model loading
included. Each engine starts three of the six sessions, so each engine
gets three cold readings. The second engine's start in a session is a
warm start and is never reported as cold.

**Sustained decode.** For P2, in every run: count generated tokens from
token 33 to token 256 (the first 32 are left out, so loading and warm-up
do not enter the number). Sustained decode = 224 divided by the seconds
that span takes, in tokens per second. If a run ends before 256 tokens,
the span is token 33 to the final token, and the shorter span is written
beside the number. Each engine runs P2 once per session, six readings in
total; report all six and their middle value.

**Peak host memory.** During each engine's runs, sample the resident set
size of the engine's whole process tree every 100 ms (on Linux:
`ps -o rss= --ppid <pid>` plus the process itself, summed; or any sampler
the reader names in the run sheet). Peak host memory is the largest
sample, in MB. The sampling method is reported with the number, because a
100 ms sampler can miss a shorter peak.

**Peak VRAM.** During the same runs, sample
`nvidia-smi --query-gpu=memory.used --format=csv,noheader` every 100 ms.
Peak VRAM is the largest sample minus the idle reading taken just before
the engine started, in MB, reported beside the raw largest sample. The
same sampling caveat applies.

**Output match.** With greedy decoding, save the full generated text of
every prompt from every run. For each prompt, compare the two engines'
texts: exact match, yes or no. Where the answer is no, record the
position of the first differing token and print both texts' next 20
tokens from that position. Match is reported per prompt, never merged
into one figure across prompts, and a mismatch is a result to describe,
not an error to average away: two engines may both be working as designed
and still differ, for example through different rounding in the maths.

## Reporting

Per engine: cold start (the three readings and their middle value),
sustained decode (the six readings and their middle value), peak
host memory (largest across runs), peak VRAM (largest across runs), and
the output match lines per prompt. The run sheet header records: laptop
model, GPU name and total VRAM, driver version, operating system, both
engines' names, versions, and build or commit identifiers, the model
file name, size, and SHA-256, and the date.

## What this comparison cannot show

Quality beyond the match lines (a matched output can still be a poor
answer); behaviour at context lengths other than 2048; behaviour under
sampling settings; and any model whose bytes are not the recorded file.
A result at 4 GB says what these two engines did on this machine with
this file, and the run sheet is written so that a second reader with the
same class of laptop can repeat it and compare readings.

---

# Zwaan comparison — run sheet

## Header (fill in before the first run)

- Date:
- Laptop model:
- GPU name / total VRAM:
- Driver version:
- Operating system:
- Engine Z: name, version, build or commit:
- Engine R: name, version, build or commit:
- Model file name:
- Model file size (bytes):
- Model file SHA-256:
- Settings an engine could not match (named before the runs, or "none"):
- Host-memory sampling method:
- Idle VRAM reading before each engine start (per session):

## Per session (six sessions; starting engine alternates Z, R, Z, R, Z, R)

| Session | First engine | Cold start (s) | Second engine |
|---|---|---|---|
| 1 | Z | | R |
| 2 | R | | Z |
| 3 | Z | | R |
| 4 | R | | Z |
| 5 | Z | | R |
| 6 | R | | Z |

## Per engine, per session

| Engine | Session | Decode span (tokens) | Decode seconds | Tokens/s | Peak host memory (MB) | Peak VRAM raw (MB) | Peak VRAM over idle (MB) |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

## Output match (one line per prompt, from the saved texts)

| Prompt | Exact match (yes/no) | First differing token position | Notes |
|---|---|---|---|
| P1 | | | |
| P2 | | | |
| P3 | | | |
| P4 | | | |

## Summary (middle value = median of the readings)

| Measure | Engine Z | Engine R |
|---|---|---|
| Cold start, median of 3 (s) | | |
| Sustained decode, median of 6 (tokens/s) | | |
| Peak host memory, largest (MB) | | |
| Peak VRAM over idle, largest (MB) | | |

---

## Optional Zwaan Extensions (Additive — Do Not Replace the Run Sheet)

As agreed with `nootxlm` in [post #13](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039/13) and [post #14](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039/14), Zwaan tooling may emit the following fields **alongside** (never replacing) the preserved run sheet above:

- Exact token-ID sequences, prompt token IDs, and first-divergence logit/top-k/margin diagnostics.
- Recursive process-tree RSS/PSS sampling (plus exact sampling interval and PID list).
- GPU/CPU thermal readings, clock frequencies, and power-limit state per session.
- Explicit early-EOS handling (`generated_tokens < 256` span count and exact timing boundary timestamps).
- Independent second-reader run archive links (`docs/measurements/...`) when completed.
- **Memory safety floor telemetry** (`benchmark.safety_floors`, optional & additive): dynamic runtime-matched floors (`host_available_floor_bytes = clamp(6% effective_total_ram, 256 MiB, 2048 MiB)`, Linux `swap_free_floor_bytes = swap_total / 8` or `NOT_APPLICABLE`, discrete `vram_free_floor_bytes = vram_reserve_bytes` or `NOT_APPLICABLE` on UMA/CPU-only, Windows commit limit tracked separately from Linux swap) alongside observational `readiness_timeout_ms`. Each floor reports configured value, observed minimum, headroom, breach count, breach duration (ms), max breach magnitude (bytes), breach phases (`readiness`/`prefill`/`decode`), enforcement mode (`runtime_enforced` vs `benchmark_observational`), and status (`PASS` / `BREACH` / `NOT_APPLICABLE` / `UNAVAILABLE`). Unmeasurable metrics remain JSON `null` / `UNAVAILABLE` (never coerced to `0`), paired with `peak_anon`, `peak_rss`, `peak_swap`, `swap_peak_delta`, `peak_file_backed`, `major_page_faults`, `disk_read_bytes`, `psi_some`/`psi_full`, `repack_strategy`, `expert_cache_status`, `fallback_reason`, sampling interval, and discrete-polling caveat.
- **Repack trade-off matrix** (optional & additive): compares `CPU_REPACK=OFF`, `CPU_REPACK=ON` (with `MADV_COLD` + `MemFree`-gated reclaim), and adaptive/default across normal, warm-cache, user-space `posix_fadvise(DONTNEED)` cold-model, 3× sequential, and guarded high-pressure conditions (zero OS `sysctl`/swappiness/MGLRU/zram edits; unmatched `ec_cap` or strategy explicitly labeled).

### Serving & Production Validation Extension (`zwaan.nootxlm.serving.v1`, Additive)

Extends the preserved single-request `nootxlm` run sheet above for multi-request native serving, prefix caching, closed-loop resource adaptation, and matched Z6 regression gating — **without creating a second benchmark framework** or altering any table in the original run sheet. Implemented as additive Rust types and validation helpers in `rust/crates/zwaan-cli/src/bench_report/serving_ext.rs` (attached optionally under `benchmark.serving_extension`).

```json
{
  "schema_version": "zwaan.nootxlm.serving.v1",
  "workload_kind": "physical_gpu | synthetic_test | hardware_only",
  "status": "PASS | FAIL | NOT_RUN",
  "not_run_reason": null,
  "matched_z6_single_req_gate": {
    "status": "PASS | FAIL | NOT_RUN",
    "baseline_ref": "d0ec16d6",
    "model_sha256": "<hex>",
    "decode_span_tok_s_delta_pct": 0.0,
    "prefill_tok_s_delta_pct": 0.0,
    "peak_rss_delta_mib": 0.0,
    "peak_vram_delta_mib": 0.0,
    "logit_parity_ok": true,
    "not_run_reason": null
  },
  "concurrency_matrix": [
    {
      "clients": 1,
      "status": "PASS | FAIL | NOT_RUN",
      "not_run_reason": null,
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
  "expert_residency_validation": {
    "status": "NOT_RUN",
    "not_run_reason": "Optional Benny Labs 4-way matched-capacity generalization backlog.",
    "attribution": "Benny Labs",
    "strategy": null,
    "cache_capacity_slots": null,
    "prefill_hit_rate": null,
    "decode_hit_rate": null,
    "profile_prompt_set_sha256": null,
    "eval_in_domain_sha256": null,
    "eval_out_of_domain_sha256": null,
    "h2d_bytes": null,
    "d2h_bytes": null,
    "transfer_ms": null,
    "saved_compute_ms": null
  },
  "sampling_caveat": "Discrete polling outside decode hot path; sub-interval dips may go unobserved."
}
```

Rules (enforced by `serving_ext.rs`):

- **Physical vs synthetic separation:** Every record MUST set `workload_kind` (`physical_gpu`, `synthetic_test`, or `hardware_only`). Synthetic profiles/fixtures (`synthetic_test`) are NEVER merged into physical GPU throughput tables or cited as roofline claims.
- **`NOT_RUN` null semantics:** Unexecuted tiers (missing `8–80 GB` physical GPUs, physical Apple Metal, Vulkan, AMD ROCm/MI300X, local CUDA `12.8`, or concurrency counts exceeding host VRAM) MUST emit `"status": "NOT_RUN"`, a non-empty `"not_run_reason"`, and JSON `null` for unmeasured metrics (never coerced to `0` or `false`).
- **Cold vs warm separation:** Warm prefix-cache hits MUST be reported via `prefix_cache` telemetry and separated from uncached prefill metrics.
- **SLO goodput & tail latency:** Report `ttft_with_queue_ms` and `ttft_without_queue_ms` separately, full `p50/p95/p99` ITL and E2E percentiles, `429`/`504`/cancelled counts, and `slo_goodput_req_s` over total *offered* requests.
- **Safety floor reuse:** Reuses `benchmark.safety_floors` verbatim via `safety_floors_ref` rather than duplicating floor fields.
- **Expert-residency generalization backlog (credit: Benny Labs):** Optional `expert_residency_validation` tracks phase-separated prefill/decode hit rates, H2D/D2H transfer cost vs saved compute, and strictly disjoint prompt-set SHA-256 digests (`profile` vs held-out `in_domain` / `out_of_domain`) across static pinning, adaptive caching, frozen domain-profile, and domain-profile + adaptive arms. Unrun arms stay `NOT_RUN`.
- **Privacy preservation (`#40`):** Scrub filesystem paths, usernames, hostnames, PCI bus IDs, and bearer/API tokens before emitting any shareable artifact.

### Sequence-Aware Resource Safety Validation Extension (`D-11`, `nootxlm` Addendum — Additive)

> **Attribution:** Credit **`nootxlm`** for the sequence-condition hypothesis, controlled recovery experiment, and observed-versus-enforced safety distinction (`docs/research/z10a/12-research-decision-ledger.md#d-11`). Implemented as additive optional `sequence_validation` inside `rust/crates/zwaan-cli/src/bench_report/serving_ext.rs` and automated by `tools/bench/nootxlm_sequence_harness.py` (extends this document; zero duplicate protocol).

**Invariant:** *"A sampled measurement is not proof that a resource floor was continuously maintained."*

#### 1. Mandatory Experiments (A–D)
- **Experiment A — Accumulated Pressure (`experiment_a_accumulated_pressure`):** `>= 3` consecutive cold-model starts without artificially clearing residual system pressure (no `drop_caches`, swap toggles, `sysctl`, or killing unrelated PIDs).
- **Experiment B — Controlled Recovery (`experiment_b_controlled_recovery`):** Repeat the same sequence waiting for swap and memory-pressure indicators to return within a predefined baseline tolerance. If natural recovery cannot complete within the configured timeout, set `recovery_timed_out: true` and record the failure explicitly.
- **Experiment C — Matched-Capacity Repacking (`experiment_c_matched_capacity_repack`):** Compare `CPU_REPACK=OFF`, `CPU_REPACK=ON`, current default, and the proposed Zwaan-owned `D-04` replacement using **identical `matched_expert_cache_slots`** and matched execution settings.
- **Experiment D — Mixed Workload Sequences (`experiment_d_mixed_transitions`):** Validate all 8 transitions:
  1. `repeated_same_model` — repeated loading of the same model
  2. `architecture_switch` — switching between different model architectures
  3. `quantization_switch` — switching between different quantization formats
  4. `short_to_long_context` — short-to-long context transitions
  5. `serving_then_model_switch` — concurrent serving followed by model switching
  6. `failed_alloc_then_valid_workload` — failed allocation followed by a valid workload
  7. `cancel_then_recovery` — cancellation and subsequent recovery
  8. `multi_gpu_placement_change` — multi-GPU placement changes (marked `NOT_RUN` / `HARDWARE_BLOCKED` on single-GPU hosts)

#### 2. Observed vs Enforced Safety (8 Distinctions)
Each `sequence_validation.safety_distinctions` record separates: (1) `configured_floors`, (2) `predicted_floor_violations`, (3) `observed_floor_violations`, (4) `enforced_admission_limits`, (5) `watchdog_interventions`, (6) `aborted_workloads`, (7) `recovery_outcomes`, and (8) `unobserved_interval_caveat`.

#### 3. Sequence-Level Metrics (13 Required — `measured` / `estimated` / `unavailable` Separated)
Every metric uses `{ "value": <number|null>, "basis": "measured" | "estimated" | "unavailable" }`; `unavailable` MUST stay `null` (never coerced to `0`):
1. `peak_additional_swap_mib` & `cumulative_additional_swap_mib`
2. `min_resource_headroom_mib`
3. `observed_floor_violations` & `enforced_floor_violations`
4. `time_below_floor_ms`
5. `resource_recovery_time_ms`
6. `admission_count` & `rejection_count`
7. `model_readiness_latency_ms`
8. `per_run_decode_tok_s` & `sequence_throughput_tok_s`
9. `reclamation_efficiency_pct`
10. `residual_allocations_mib` & `fragmentation_ratio`
11. `telemetry_overhead_pct`
12. `watchdog_interventions`
13. `successful_completion_ratio`

**Retention Rule:** Preserve raw JSONL outputs, failed runs, and aborted sequences verbatim (`raw_run_refs`, `failed_or_aborted_run_refs`); never delete or average away failed/aborted entries.

#### 4. Environment Telemetry, Thermal Gates & Drift Isolation
Captured read-only via `tools/bench/env_telemetry.py` before, during (polling), and after every session: `platform_profile`, `ac_online`, `scaling_governor`, `energy_performance_preference`, `intel_pstate_no_turbo`, RAPL PL1/PL2, idle and load-sampled CPU/GPU clocks, GPU power draw / enforced limit / max limit / `clocks_event_reasons.active`, `hwmon` temperatures, and fan RPM (or `"UNAVAILABLE"` when sysfs omits it).
- **Pre-run thermal gate:** `GPU < 75°C` and `CPU < 80°C`.
- **Safety abort:** terminate active child process group and cool down if `GPU >= 90°C` or `CPU >= 95°C`.
- **Taint flag:** mark run `tainted: true` if `GPU >= 92°C` or NVML `sw_thermal_slowdown` / `hw_thermal_slowdown` asserts.
- **Drift guard:** flag `ENVIRONMENT_DRIFT` if power profile, AC state, governor, EPP, `no_turbo`, RAPL PL1/PL2, driver version, or GPU power limit differs from baseline snapshot. Unrecorded historical power settings MUST be labeled `UNKNOWN` and power-profile deltas MUST NEVER be attributed to engine software.

### Long-Context State-Reuse & Live Expert-Residency Suite (`#39` / `BENNY-9.3` — Additive)

Automated via `tools/bench/state_reuse_and_benny_suite.py`:
- **`#39` 2K–64K state-reuse sweep:** measures cold vs warm reuse, `hit_rate` and `compatible_hit_rate` (never reporting a reuse ratio without hit rate), lookup/restore/eviction/COW costs, and models both **`8%` realistic** and **`100%` best-case** amortized TTFT/E2E economics. Contexts exceeding host VRAM/RAM safely emit `HARDWARE_BLOCKED`.
- **`BENNY-9.3` 4-way expert-residency sweep (credit: Benny Labs):** compares (1) static pinning, (2) adaptive caching, (3) frozen domain-profile, and (4) domain-profile + adaptive at matched slot capacity with strictly disjoint SHA-256 prompt sets (`profile`, `eval_in_domain`, `eval_out_of_domain`), reporting phase-separated prefill/decode hit rates and H2D/D2H cost vs saved compute.
