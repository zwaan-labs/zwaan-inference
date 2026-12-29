# Z10-B.0 4-Stage Hardware-Config Isolation Ledger (Stage 4 Dynamic Boost Canonical)

> **SOLE CANONICAL BASELINE:** **Stage 4** (`performance`, `ACAD=1`, `no_turbo=0` @ `4.4 GHz`, `nvidia-powerd` `active/enabled` Dynamic Boost `60 W default / 80–90 W dynamic / 90 W max`, max external cooling) on unmodified `b9894d9c`. Stages 2 (`a47c38f5`) and 3 (`2e9275de` / `594511ff`) are archived as **`INVALIDATED_ENV_TRANSITION`**. **NEVER attribute environment deltas to Z10-B software.**

## 1. 4-Stage Environment Ledger

| Field | S1 Low-Power | S2 `no_turbo=1` (`INVALIDATED`) | S3 `no_turbo=0` mid-DB (`INVALIDATED`) | S4 Dynamic Boost (**CANONICAL**) |
|---|---|---|---|---|
| `platform_profile` | `UNKNOWN (pre-2026-12-26 low-power profile)` | `performance` | `performance` | `performance` |
| `nvidia-powerd` | `UNKNOWN (pre-2026-12-26 low-power profile)` | `not captured` | `not captured (shifted 60->80->90W)` | `active` / `enabled` |
| `no_turbo` / max kHz | `UNKNOWN (pre-2026-12-26 low-power profile)` | `1` / `3100000` | `0` / `4400000` | `0` / `4400000` |
| RAPL PL1 / PL2 (`energy_uj`) | `UNKNOWN (pre-2026-12-26 low-power profile)` | `60W / 64W` | `60W / 64W` | `60.0W / 64.0W` (readable: `False`) |
| GPU def / enf / max (W) | `UNKNOWN (pre-2026-12-26 low-power profile)` | `N/A / 60 / 90` | `N/A / 60->90 / 90` | `60.0 / 90.0 / 90.0` |
| Fan / cooling | `UNKNOWN (pre-2026-12-26 low-power profile)` | `maximum_fan_speed` (RPM `UNAVAILABLE`) | `maximum_external_cooling` (RPM `UNAVAILABLE`) | `maximum_external_cooling` (RPM `UNAVAILABLE`) |
| Overall drift vs ref | N/A | N/A | `60->80->90W` caught | `OK` |

## 2. 4-Stage Throughput (`b9894d9c` Stage 4 vs Archived Stages)

| Cell | S1 Low-Pwr Dec/PP | S2 `nt=1` Dec/PP | S3 `nt=0` Dec/PP | S4 DB Dec/PP | Δ S4 vs S1 (Dec/PP) | S4 Status / Label |
|---|---|---|---|---|---|---|
| `qwen25_05b_gpu_z77_z9` | 336.626/6896.400 | 337.966/7125.400 | 336.528/7945.450 | 344.006/6982.080 | +2.19%/+1.24% | `OK` / `VERIFIED_REAL_MODEL` |
| `qwen25_05b_gpu_z7` | 332.812/13902.600 | 333.155/13865.100 | 331.775/13888.300 | 340.512/13074.100 | +2.31%/-5.96% | `OK` / `VERIFIED_REAL_MODEL` |
| `qwen25_05b_cpu_z7` | 72.453/158.057 | 76.966/144.197 | N/A/N/A | 75.242/129.034 | +3.85%/-18.36% | `ABORTED` / `NOT_TESTED` |
| `qwen35_08b_gpu_z7` | 166.047/8127.890 | 168.697/8216.240 | 166.145/8226.580 | 172.728/8139.180 | +4.02%/+0.14% | `OK` / `VERIFIED_REAL_MODEL` |
| `olmoe_gpu_z7` | 204.445/2375.290 | 207.990/2422.080 | 207.429/2424.490 | 221.113/2628.350 | +8.15%/+10.65% | `OK` / `VERIFIED_REAL_MODEL` |
| `olmoe_moe_cpu_z7` | 62.268/167.438 | 59.513/165.033 | 67.780/167.896 | 65.579/167.598 | +5.32%/+0.10% | `OK` / `VERIFIED_REAL_MODEL` |
| `gemma4_e4b_partial_ngl21_z7` | 13.033/433.989 | 12.521/783.004 | N/A/N/A | N/A/N/A | N/A/N/A | `ABORTED` / `NOT_TESTED` |
| `gemma4_26b_moe_cpu_z7` | 15.984/32.089 | N/A/N/A | N/A/N/A | N/A/N/A | N/A/N/A | `ABORTED` / `NOT_TESTED` |

## 3. Stage 4 Dynamic Boost Power, Clocks, Throttles & Safety Gates

| Cell | GPU Pwr `p50/max` (W) | Enforced Lim `min/max` (W) | `>60W` sustained? | GFX/MEM Clk `max` (MHz) | CPU Clk `p50/max` (MHz) | Core/Pkg Throttle Δ | CPU/GPU Peak (°C) | Glitches | Tainted? |
|---|---|---|---|---|---|---|---|---:|---|
| `qwen25_05b_gpu_z77_z9` | `12.460/29.630` | `90.000/90.000` | `NOT_OBSERVED` (0.000s, pk `29.630W`) | `1485.000/6001.000` | `2588.200/4147.400` | `10/5` (`12ms`) | `65.000/58.840` | `0` | `False` |
| `qwen25_05b_gpu_z7` | `49.820/73.480` | `90.000/90.000` | `OBSERVED` (0.771s, pk `73.480W`) | `1965.000/6001.000` | `3331.600/4399.400` | `2/1` (`1ms`) | `78.000/63.090` | `0` | `False` |
| `qwen25_05b_cpu_z7` | `12.570/37.790` | `88.880/90.000` | `NOT_OBSERVED` (0.000s, pk `37.790W`) | `1965.000/6001.000` | `3093.300/4148.400` | `2036/798` (`2326ms`) | `95.000/55.690` | `0` | `False` |
| `qwen35_08b_gpu_z7` | `12.510/74.790` | `80.000/90.000` | `OBSERVED` (0.543s, pk `74.790W`) | `1965.000/6001.000` | `3165.200/4400.000` | `68/31` (`150ms`) | `75.000/64.220` | `0` | `False` |
| `olmoe_gpu_z7` | `12.890/84.220` | `90.000/90.000` | `OBSERVED` (0.556s, pk `84.220W`) | `1972.000/6001.000` | `3043.200/4400.000` | `30/15` (`93ms`) | `85.000/66.030` | `0` | `False` |
| `olmoe_moe_cpu_z7` | `27.030/43.680` | `90.000/90.000` | `NOT_OBSERVED` (0.000s, pk `43.680W`) | `1957.000/6001.000` | `3200.000/4371.200` | `2784/1115` (`3271ms`) | `94.000/58.840` | `0` | `False` |
| `gemma4_e4b_partial_ngl21_z7` | `12.660/18.170` | `80.000/90.000` | `NOT_OBSERVED` (0.000s, pk `18.170W`) | `1485.000/6001.000` | `3400.000/4400.000` | `2014/740` (`2031ms`) | `96.000/56.190` | `0` | `False` |
| `gemma4_26b_moe_cpu_z7` | `12.580/17.390` | `90.000/90.000` | `NOT_OBSERVED` (0.000s, pk `17.390W`) | `1485.000/6001.000` | `3445.700/4398.500` | `380/153` (`643ms`) | `95.000/56.190` | `0` | `False` |

## 4. Disclosures

- **Safety gates intact:** Pre-run `GPU < 75°C / CPU <= 65°C` target (`< 80°C` ceiling), abort `GPU >= 90°C / CPU >= 95°C`, taint `GPU >= 92°C` or HW/SW thermal slowdown; zero OS mutations.
- **CPU RAPL redistribution (`energy_uj`):** Unreadable without root on this host -> reported `UNAVAILABLE` (never guessed or coerced to `0`).
- **`gemma4_e4b_partial_ngl21_z7` confounder:** `715c950..b9894d9c` includes `bc24f90` (`#52` shared-KV row pruning); never attribute that prefill jump to Dynamic Boost or power profile alone.
- **Historical Stage 1:** Unrecorded sysfs fields remain `UNKNOWN (pre-2026-12-26 low-power profile)`. Stages 2 & 3 remain archived as `INVALIDATED_ENV_TRANSITION`.
