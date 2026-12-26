# Z10-B.0 3-Stage Power-Profile & Turbo Isolation Baseline

> **Canonical Baseline Status:** Stage 3 (`performance`, `intel_pstate.no_turbo=0`, `scaling_max_freq=4400000` kHz / `4.4 GHz`, max external cooling) on **unmodified `b9894d9c`** (`scratch/z7-builds/integrated/cmake/z5_native_bench`, unpatched GGML `scratch/z66-results/backend-base`) is the **CANONICAL Z10-B BASELINE**. Stage 2 (`no_turbo=1`, `3.1 GHz`, commit `a47c38f5`) is preserved archived as **`INVALIDATED_ENV_TRANSITION`**. **NEVER attribute environment deltas to Z10-B software.**

## 1. 3-Stage Environment Matrix

| Setting | Stage 1: Low-Power (Historical) | Stage 2: `perf` `no_turbo=1` (`INVALIDATED_ENV_TRANSITION`) | Stage 3: `perf` `no_turbo=0` (**CANONICAL**) |
|---|---|---|---|
| `platform_profile` | `UNKNOWN (pre-2026-12-26 low-power profile)` | `performance` | `performance` |
| Cooling / Fan mode | `UNKNOWN (pre-2026-12-26 low-power profile)` | `maximum_fan_speed` (RPM: `UNAVAILABLE`) | `maximum_external_cooling` (RPM: `UNAVAILABLE`) |
| `ac_online` | `UNKNOWN (pre-2026-12-26 low-power profile)` | `{'ACAD': '1'}` | `{'ACAD': '1'}` |
| `scaling_governor` / EPP | `UNKNOWN (pre-2026-12-26 low-power profile)` | `powersave` / `performance` | `powersave` / `performance` |
| `intel_pstate.no_turbo` / max kHz | `UNKNOWN (pre-2026-12-26 low-power profile)` | `1` / `3100000` | `0` / `4400000` |
| RAPL `package-0` PL1 / PL2 | `UNKNOWN (pre-2026-12-26 low-power profile)` | `60.0 W` / `64.0 W` | `60.0 W` / `64.0 W` |
| GPU driver / enforced / max | `620.85.02` / `UNKNOWN (pre-2026-12-26 low-power profile)` | `620.85.02` / `60.0 W` / `90.0 W` | `620.85.02` / `60.0 W` / `90.0 W` |
| Drift vs canonical ref | N/A | N/A | `OK` |

## 2. 3-Stage Throughput Comparison (Unmodified `b9894d9c` vs Historical)

| Cell | S1 Low-Pwr Dec / PP | S2 `no_turbo=1` Dec / PP | S3 `no_turbo=0` Dec / PP | Δ S3 vs S1 (Dec / PP) | Δ S3 vs S2 (Dec / PP) | S3 Status / Label |
|---|---|---|---|---|---|---|
| `qwen25_05b_gpu_z77_z9` | 336.626 / 6896.400 | 337.966 / 7125.400 | 336.528 / 7945.450 | -0.03% / +15.21% | -0.43% / +11.51% | `OK` / `VERIFIED_REAL_MODEL` |
| `qwen25_05b_gpu_z7` | 332.812 / 13902.600 | 333.155 / 13865.100 | 331.775 / 13888.300 | -0.31% / -0.10% | -0.41% / +0.17% | `OK` / `VERIFIED_REAL_MODEL` |
| `qwen25_05b_cpu_z7` | 72.453 / 158.057 | 76.966 / 144.197 | N/A / N/A | N/A / N/A | N/A / N/A | `ABORTED` / `NOT_TESTED` |
| `qwen35_08b_gpu_z7` | 166.047 / 8127.890 | 168.697 / 8216.240 | 166.145 / 8226.580 | +0.06% / +1.21% | -1.51% / +0.13% | `ABORTED` / `NOT_TESTED` |
| `olmoe_gpu_z7` | 204.445 / 2375.290 | 207.990 / 2422.080 | 207.429 / 2424.490 | +1.46% / +2.07% | -0.27% / +0.10% | `OK` / `VERIFIED_REAL_MODEL` |
| `olmoe_moe_cpu_z7` | 62.268 / 167.438 | 59.513 / 165.033 | 67.780 / 167.896 | +8.85% / +0.27% | +13.89% / +1.73% | `ABORTED` / `NOT_TESTED` |
| `gemma4_e4b_partial_ngl21_z7` | 13.033 / 433.989 | 12.521 / 783.004 | N/A / N/A | N/A / N/A | N/A / N/A | `ABORTED` / `NOT_TESTED` |
| `gemma4_26b_moe_cpu_z7` | 15.984 / 32.089 | N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A | `ABORTED` / `NOT_TESTED` |

## 3. Stage 3 Sustained Clocks, Thermal Throttle Deltas & NVML Glitch Audit

| Cell | CPU Clock `p50/mean/max` (all cores, MHz) | Core/Pkg Throttle Δ (cnt / ms) | CPU/GPU Peak (°C) | GPU Pwr / SM (W / MHz) | NVML Glitch | Swap Δ (MiB) | Tainted? |
|---|---|---|---|---|---:|---:|---|
| `qwen25_05b_gpu_z77_z9` | `2034.700` / `2321.100` / `4355.800` | `60` / `30` (`143 ms`) | 93.000 / 60.810 | 31.820 / 1912.000 | `0` | 0.000 | `False` |
| `qwen25_05b_gpu_z7` | `3307.100` / `2667.500` / `4317.200` | `68` / `34` (`88 ms`) | 93.000 / 63.340 | 59.960 / 1912.000 | `0` | -0.004 | `False` |
| `qwen25_05b_cpu_z7` | `2950.000` / `2450.200` / `4264.000` | `428` / `168` (`429 ms`) | 96.000 / 55.530 | 12.320 / 1485.000 | `0` | N/A | `False` |
| `qwen35_08b_gpu_z7` | `3846.000` / `3187.600` / `4400.000` | `168` / `80` (`429 ms`) | 95.000 / 62.590 | 58.010 / 1822.000 | `0` | -0.027 | `False` |
| `olmoe_gpu_z7` | `1893.100` / `2201.900` / `4400.100` | `158` / `69` (`249 ms`) | 93.000 / 62.340 | 59.990 / 1965.000 | `0` | 0.000 | `False` |
| `olmoe_moe_cpu_z7` | `3200.000` / `2831.700` / `4400.000` | `1808` / `677` (`1264 ms`) | 95.000 / 58.750 | 27.680 / 1965.000 | `0` | -0.004 | `False` |
| `gemma4_e4b_partial_ngl21_z7` | `3200.200` / `2606.700` / `4400.000` | `1120` / `413` (`1143 ms`) | 95.000 / 56.280 | 18.010 / 1485.000 | `0` | N/A | `False` |
| `gemma4_26b_moe_cpu_z7` | `3138.700` / `2633.200` / `4400.000` | `1580` / `587` (`1729 ms`) | 95.000 / 56.280 | 20.470 / 1485.000 | `0` | N/A | `False` |

## 4. Disclosures & Confounders

- **Historical unrecorded settings:** Stage 1 (`low-power`) lacked structured sysfs RAPL/EPP/`no_turbo` snapshots; unrecorded fields are explicitly marked `UNKNOWN (pre-2026-12-26 low-power profile)`.
- **`gemma4_e4b_partial_ngl21_z7` confounder:** `715c950..b9894d9c` includes `bc24f90` (`feat(gemma4): prune non-output rows before shared KV layers (#52)`); Stage 3 vs Stage 2 isolates the pure `no_turbo=1 -> no_turbo=0` delta on identical `b9894d9c` bytes.
- **Safety gates intact:** Pre-run `GPU < 75°C / CPU < 80°C`, abort `GPU >= 90°C / CPU >= 95°C`, taint `GPU >= 92°C` or NVML HW/SW thermal slowdown. Any aborted cell is preserved honestly in `scratch/z10b-results/b0/perf_turbo_on_b9894d9c_summary.json`.
- **NVML glitch filtering:** Power readings `> 2.0 * power.max_limit` (`> 180.0 W` on 90 W max RTX 3050 Ti) are flagged in `nvml_power_glitch_samples` and excluded from peak/mean power while raw glitch values are preserved.
- **Discrete polling caveat:** `250 ms` polling outside decode hot path may miss sub-interval spikes.
- **Machine-readable summary:** [`power-profile-isolation.json`](power-profile-isolation.json).
