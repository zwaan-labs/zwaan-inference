# Thermal Watchdog Audit, Core 0/2 Diagnosis & Backlog Reconciliation

- **Date:** `2026-12-26`
- **Branch:** `sprint/z10b-integrated` (code fixes applied on top of `9171468c`, no push/merge/tag/release)
- **Diagnostic trace:** `scratch/z10b-results/gemma26_validation/watchdog_diag_trace.json` (`730,620` bytes, `diag_run_1`)
- **Stage 4 hardware baseline:** `platform_profile=performance`, `ACAD=1`, `no_turbo=0` (`4.4 GHz`), `nvidia-powerd` active+enabled (`60 W` default / `80–90 W` dynamic / `90 W` max), `maximum_external_cooling`, `/tmp/zwaan-global-hw.lock` idle
- **Status:** **Hardware benchmarking paused tonight** pending physical cooling maintenance on the reference laptop (`i5-11300H`) scheduled for `2026-12-27`.

---

## 1. Watchdog Implementation Audit Summary

1. **Single-sample immediate termination confirmed (`YES`):**
   - `LoadSampler._loop()` (`tools/bench/env_telemetry.py`) evaluates `cpu_temp_c >= abort_cpu_c` (`DEFAULT_ABORT_CPU_C = 95.0`) and `gpu_temp_c >= abort_gpu_c` (`DEFAULT_ABORT_GPU_C = 90.0`) on every tick. The first threshold hit sets `abort_reason`, fires `on_abort(reason)`, and returns immediately.
   - `read_hwmon()` takes `max()` across all `_CPU_TEMP_CHIPS` sensors (`Package id 0` + `Core 0..3` on `hwmon4/coretemp`).
   - Confirmed live in `diag_run_1`: `idx=77` (`26.338 s`) read `94.0 °C`; `idx=78` (`26.684 s`) read `97.0 °C` and immediately delivered `SIGTERM` to `pgid(603299)` (exit `rc=-15` at `27.159 s`, `drift_pre=OK`, `drift_post=OK`, `swap 1501.35 -> 1502.33 MiB`).
2. **Sustained Core 0/2 thermal saturation (`diag_run_1`, `27.159 s` active + `8.0 s` post-exit):**
   - **Verdict:** **Sustained thermal saturation on Core 0 and Core 2**, NOT a transient single-sample spike.
   - `coretemp` (`hwmon4`, `high=crit=100.0 °C`, `crit_alarm=0`) refreshes on a **`1.0 s` kernel cache** (`25` updates in `27.16 s`, `intervals_s` `min 1.0 / p50 1.0 / mean 1.038 / max 1.1 s`), whereas `thermal_zone8` (`x86_pkg_temp`) is uncached (`x86 - coretemp_pkg`: `p50 +2.0 °C`, `mean +2.89 °C`, range `-32.0..+40.0 °C`).
   - **Per-core peaks / sustained means:**
     - `Core 0`: peak `97.0 °C`, mean `72.96 °C`, last `5 s` `88.02 °C`, last `2 s` `94.57 °C` -> **`1,092` events / `4,185 ms` (`15.50%`)** throttle.
     - `Core 2`: peak `96.0 °C`, mean `70.61 °C`, last `5 s` `85.92 °C`, last `2 s` `94.10 °C` -> **`313` events / `974 ms` (`3.61%`)** throttle.
     - `Core 1`: peak `66.0 °C`, mean `49.96 °C`, last `2 s` `61.43 °C` -> **`0 / 0 ms`** throttle.
     - `Core 3`: peak `61.0 °C`, mean `49.29 °C`, last `2 s` `60.43 °C` -> **`0 / 0 ms`** throttle.
   - **Package PROCHOT & uncached excursions:** `package = 1,107 events / 4,236 ms` (`15.69%` full run; **`1,761 ms / 35.22%` in final `5 s`**, **`619 ms / 30.95%` in final `2 s`**). Uncached `x86_pkg_temp` spent `3.00 s` (`11.1%`) `>= 95 °C` and `6.90 s` (`25.6%`) `>= 92 °C`, oscillating `81–98 °C` under active PROCHOT clamping. `coretemp_max` spent `6.70 s` (`24.8%`) `>= 90 °C` and `4.70 s` (`17.4%`) `>= 92 °C` (`6` consecutive `LoadSampler` ticks at `94.0 °C` immediately before `97.0 °C`).
   - **GPU stayed cool:** peak `56.62 °C`, peak `49.47 W` (mean `26.07 W`, enforced limit `85.46–90.0 W`), SM peak `1,980.0 MHz`, peak VRAM `3,228.0 MiB`, zero thermal/power slowdowns.
   - **Effective CPU clocks:** overall `mean 3,155.9 / p50 3,641.4 / max 4,403.7 MHz`; final `5 s` `mean 3,303.9 / p50 3,500.0 / min 200.0 MHz`.
   - **Prior `LoadSampler` interval inflation:** configured `0.25 s`, measured `p50 0.3400 s / mean 0.3421 s / max 0.3763 s` due to sleep-after-`nvidia-smi`.
   - **C++ runtime guard (separate, unchanged):** `engine/src/zwaan_qwen2_eval.cpp:217-227` reads `temp1_input` (`Package id 0`) with hysteresis (`>= 92 °C` / `< 80 °C`) every 32 decode tokens **only** when `auto_threads_decode_` (`n_threads <= 0`) is enabled; inactive for fixed `nt=4`.

---

## 2. Approved Fixes Implemented (Options 2 & 3 Only)

- **Option 1 NOT applied:** All thermal thresholds (`DEFAULT_ABORT_CPU_C = 95.0`, `DEFAULT_ABORT_GPU_C = 90.0`, `DEFAULT_PRE_GPU_MAX_C = 75.0`, `DEFAULT_PRE_CPU_MAX_C = 80.0`) and immediate single-sample abort semantics are preserved verbatim.
- **`tools/bench/ab_gatekeeper.py` (missing thermal abort callback fixed):** Added `_run_guarded_command()` running each child in its own process group (`start_new_session=True`) with `LoadSampler(..., on_abort=_on_abort)` executing `SIGTERM` -> bounded `SIGKILL` escalation (plus race handling and `finally` cleanup). Exposed `abort_sensor`, `cpu_temp_peak_c`, `cpu_temp_peak_sensor`, `x86_pkg_temp_peak_c`, and `sampling_dt_s_stats`.
- **`tools/bench/env_telemetry.py` & `tools/bench/env_telemetry_metrics.py` (topology dedup, sensor identity & cadence):**
  - `_read_cpu_thermal_throttle()` deduplicates core counters by `(physical_package_id, core_id)` (`physical_topology`, with `thread_siblings` and `logical_fallback` fallbacks) and package counters by `physical_package_id`, preserving `per_core` as an alias of `per_physical_core`. `compute_throttle_deltas()` consumes `per_physical_core`/`per_package` (with legacy fallback).
  - Added `extract_cpu_sensor_details()` and `read_thermal_zones()` (`x86_pkg_temp`, `TCPU`), recording `cpu_hot_sensor`, `cpu_package_temp_c`, `cpu_per_sensor_temps_c`, `x86_pkg_temp_c`, `tcpu_temp_c`, and `abort_sensor` in snapshots/samples/summaries.
  - Switched `LoadSampler._loop()` to deadline-based scheduling with overrun re-anchoring and recorded `sampling_dt_s_stats`.
- **Regression suite:** `tests/test_bench_telemetry_watchdog.py` (pure CPU/stdlib/`tmp_path`, zero GPU/model execution).

> **Historical JSON caveat:** Earlier immutable Stage 4 JSON artifacts written prior to this fix contain logical-CPU-summed `core_throttle_*_delta_sum` values inflated by **`2.000×`** on HT-enabled `i5-11300H` (confirmed live in `diag_run_1`: `2,810 / 10,318 ms` vs true physical-core sum `1,405 / 5,159 ms`). Historical JSONs are left unmodified; **`package_throttle_*_delta` values were never double-counted.**

---

## 3. GitHub Issue Backlog Reconciliation (`35` Open Issues Unchanged)

Read-only reconciliation against `gh issue list -R zwaan-labs/zwaan-inference --state open` (`35` open issues, zero new issues created, zero remote mutations):

| Issue | Backlog ID | State | Reconciliation Update |
| --- | --- | --- | --- |
| `#38` | `Z10B-23` | `OPEN` | 3 harness/telemetry defects fixed locally (`ab_gatekeeper` `on_abort`, topology throttle dedup, per-core + uncached `x86_pkg_temp` + deadline cadence). Post-maintenance Stage 4 CPU/MoE cells remain pending. |
| `#26` | `Z10B-01/01b/36` | `OPEN` | `Gemma-4-26B` Stage 4 (`4.4 GHz`) validation paused pending tomorrow's physical cooling maintenance (Core 0/2 hotspot); matched fair-RR / meta-ctrl / baseline A/B/A resumes afterward. |
| `#29` | `Z10B-05b` | `OPEN` | `D-11` Exp C (`1/3`, thermal `96 °C`, `sw_d=0.0`) paused pending cooling maintenance. Separate C++ runtime `zwaan_qwen2_eval.cpp` guard (`auto_threads_decode_` only, `temp1_input`) documented as unchanged. |
| `#39` | `Z10B-24` | `OPEN` | Live `BENNY-9.3` 4-way MoE-CPU sweep paused pending cooling maintenance (`2K–32K` cold GPU already verified). |
| `#42` | `Z10B-50` | `HARDWARE_BLOCKED` | External hardware validation remains blocked; reference laptop cooling maintenance scheduled `2026-12-27`. |
