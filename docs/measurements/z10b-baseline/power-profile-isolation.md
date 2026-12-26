# Z10-B.0 Power-Profile Isolation Baseline (`low-power` -> `performance` + max fan)

> **Critical Attribution Rule:** This document isolates the **host power-profile transition** on the **unmodified `b9894d9c` canonical binary** (`scratch/z7-builds/integrated/cmake/z5_native_bench`, unpatched GGML substrate `scratch/z66-results/backend-base`). **NEVER attribute any delta below to Z10-B software changes.**

## 1. Environment Transition Matrix

| Setting | Historical (Z6 / Z7 / Z8 / Z9 / Z7.7) | Z10-B Fresh Baseline (`2026-12-26`) |
|---|---|---|
| `platform_profile` | `UNKNOWN (pre-2026-12-26 low-power profile)` | `performance` |
| Fan mode | `UNKNOWN (pre-2026-12-26 low-power profile)` | `maximum_fan_speed` (sysfs RPM: `UNAVAILABLE`) |
| `ac_online` | `UNKNOWN (pre-2026-12-26 low-power profile)` | `{'ACAD': '1'}` |
| `scaling_governor` | `UNKNOWN (pre-2026-12-26 low-power profile)` | `powersave` |
| `energy_performance_preference` | `UNKNOWN (pre-2026-12-26 low-power profile)` | `performance` |
| `intel_pstate.no_turbo` | `UNKNOWN (pre-2026-12-26 low-power profile)` | `1` (max `3100000` kHz) |
| RAPL `package-0` PL1 / PL2 | `UNKNOWN (pre-2026-12-26 low-power profile)` | `60.0 W` / `64.0 W` |
| GPU driver | `620.85.02` (per Z7/Z8 reports) | `620.85.02` |
| GPU enforced / max power limit | `UNKNOWN (pre-2026-12-26 low-power profile)` | `60.0 W` / `90.0 W` |
| Drift vs initial snapshot | N/A | `OK` |

## 2. Matched `b9894d9c` Performance-Mode vs Historical Low-Power Comparison

Note: `qwen25_05b_gpu_z77_z9` compares identical `b9894d9c` bytes directly (pure power-profile delta); Z7 cells compare `b9894d9c` against pre-fix Z7 `715c950` (`z6_vs_z7_raw_before_fix.jsonl`), which predates Z7.2 `4081a82` (no-RSS hashing) and **`bc24f90` (`gemma4` non-output row pruning before shared KV layers, `#52`)** — so the `gemma4_e4b_partial_ngl21_z7` `+80.42%` prefill jump reflects software commit `bc24f90` + environment, NOT power profile alone.

| Cell | Status / Label | Hist Decode (tok/s) | Perf Decode (tok/s) | Δ Decode | Hist PP (tok/s) | Perf PP (tok/s) | Δ PP | CPU/GPU Peak (°C) | GPU Pwr / SM (W / MHz) | Swap Δ (MiB) | Tainted? |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| `qwen25_05b_gpu_z77_z9` | `OK` / `VERIFIED_REAL_MODEL` | 336.626 | 337.966 | +0.40% | 6896.400 | 7125.400 | +3.32% | 46.000 / 51.780 | 29.500 / 1485.000 | 0.000 | `False` |
| `qwen25_05b_gpu_z7` | `OK` / `VERIFIED_REAL_MODEL` | 332.812 | 333.155 | +0.10% | 13902.600 | 13865.100 | -0.27% | 61.000 / 54.880 | 59.980 / 1980.000 | 0.000 | `False` |
| `qwen25_05b_cpu_z7` | `OK` / `VERIFIED_REAL_MODEL` | 72.453 | 76.966 | +6.23% | 158.057 | 144.197 | -8.77% | 90.000 / 48.470 | 29.300 / 1980.000 | -0.008 | `False` |
| `qwen35_08b_gpu_z7` | `OK` / `VERIFIED_REAL_MODEL` | 166.047 | 168.697 | +1.60% | 8127.890 | 8216.240 | +1.09% | 58.000 / 56.660 | 59.700 / 1897.000 | 0.000 | `False` |
| `olmoe_gpu_z7` | `OK` / `VERIFIED_REAL_MODEL` | 204.445 | 207.990 | +1.73% | 2375.290 | 2422.080 | +1.97% | 61.000 / 57.590 | 59.830 / 1972.000 | 0.000 | `False` |
| `olmoe_moe_cpu_z7` | `OK` / `VERIFIED_REAL_MODEL` | 62.268 | 59.513 | -4.42% | 167.438 | 165.033 | -1.44% | 91.000 / 53.910 | 29.920 / 1972.000 | 0.000 | `False` |
| `gemma4_e4b_partial_ngl21_z7` | `OK` / `VERIFIED_REAL_MODEL` | 13.033 | 12.521 | -3.93% | 433.989 | 783.004 | +80.42% | 90.000 / 56.840 | 28.420 / 1972.000 | -0.019 | `False` |
| `gemma4_26b_moe_cpu_z7` | `ABORTED` / `NOT_TESTED` | 15.984 | N/A | N/A | 32.089 | N/A | N/A | 96.000 / 54.470 | 18.390 / 1485.000 | N/A | `False` |

## 3. Caveats & Provenance

- Historical Z6/Z7/Z8/Z9/Z7.7 baselines lacked structured sysfs power/RAPL/EPP snapshots; every unrecorded setting is explicitly marked `UNKNOWN (pre-2026-12-26 low-power profile)`.
- **`gemma4_e4b_partial_ngl21_z7` confounder:** `715c950..b9894d9c` includes `bc24f90` (`feat(gemma4): prune non-output rows before shared KV layers (#52)`); isolate against `b9894d9c` low-power if a pure E4B power delta is ever required.
- **`gemma4_26b_moe_cpu_z7` thermal abort:** Aborted cleanly by `LoadSampler` at `cpu=96.0°C >= 95.0°C` (GPU stayed `54.47°C`, `swap_delta=0.0 MiB`). The `95°C` CPU abort gate was NOT weakened; historical Z6/Z7 runs also peaked `93–97°C` CPU on sustained 4-core AVX-512 MoE load.
- **Observed pure GPU delta (`b9894d9c` identical binary, `qwen25_05b_gpu_z77_z9`):** Decode `+0.40%`, Prefill `+3.32%` (`GPU 51.78°C / 29.5W`); sustained GPU cells hit `59.7–60.0W` (at the `60.0W` enforced limit) and `1897–1980 MHz` SM clock (`+0.10%` to `+1.73%` decode).
- Fan RPM sysfs nodes (`/sys/class/hwmon/hwmon*/fan*_input`) are absent on this laptop (`UNAVAILABLE`); `maximum_fan_speed` is user-reported.
- Discrete polling (`250 ms` outside decode hot path via `tools/bench/env_telemetry.py`) may miss sub-interval temperature/power spikes.
- Raw per-trial JSONL: `scratch/z10b-results/b0/perf_mode_b9894d9c_raw.jsonl` (not committed).
- Machine-readable summary: [`power-profile-isolation.json`](power-profile-isolation.json).
