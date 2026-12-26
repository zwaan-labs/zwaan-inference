# Z10-B.6 Live Validation Summary (Canonical `no_turbo=0 @ 4.4 GHz`)

> **Environment Ref:** `scratch/z10b-results/b0/env_telemetry_perf_turbo_on.json` (`platform_profile=performance`, `ACAD=1`, `governor=powersave`, `EPP=performance`, `no_turbo=0`, `scaling_max_freq_khz=4400000`, RAPL `60W/64W`, RTX 3050 Ti `620.85.02`, `fan_rpm_sysfs=UNAVAILABLE`).  
> **Safety Policy (#31):** Pre-run cooldown `GPU < 75°C / CPU <= 65°C`; intact abort gate `GPU >= 90°C / CPU >= 95°C`; taint `GPU >= 92°C` or HW/SW thermal slowdown; zero OS mutations.  
> **Live Drift Caught (`ENVIRONMENT_DRIFT`):** `tools/bench/env_telemetry.py` observed `gpu.enforced_power_limit_w` shifting `60.0 W -> 80.0 W -> 90.0 W` (RTX 3050 Ti Dynamic Boost up to `max_power_limit_w=90.0 W`) during the `kernels-ggml` run while `platform_profile`, `no_turbo`, `4400000` kHz, `EPP`, and RAPL stayed unchanged. Flagged honestly — never silenced.

## 1. D-11 Sequence Validation (`qwen2.5-0.5b-instruct-q4_0.gguf`, GPU, `b9894d9c`)

Raw/aborted artifacts retained under `scratch/z10b-results/b6/d11_qwen25_gpu/` (credit: `nootxlm`).

| Experiment | Status | Completion | Decode (`tok/s`, completed) | `swap_delta` (MiB) | `min_headroom` (MiB) | Observed / Enforced Floor Viol. | Watchdog Aborts |
|---|---|---:|---|---:|---:|---|---:|
| `experiment_a_accumulated_pressure` | `FAIL` (`VERIFIED_REAL_MODEL` partial, r3 `THERMAL_ABORTED`) | `2/3` (`0.6667`) | `[341.838, 341.154]` | `0.0` | `23433.66` | `0 / 0` | `1` (`expA_r3`: `cpu=95.0C>=95.0C`) |
| `experiment_b_controlled_recovery` | `FAIL` (`VERIFIED_REAL_MODEL` partial, r3 `THERMAL_ABORTED`) | `2/3` (`0.6667`) | `[337.167, 338.378]` | `0.0` | `23460.74` | `0 / 0` | `1` (`expB_r3`: `cpu=96.0C>=95.0C`, recovery `0.09 ms`) |

*Unavailable metrics remained JSON `null` (`basis="unavailable"`):* `time_below_floor_ms`, `reclamation_efficiency_pct`, `residual_allocations_mib`, `fragmentation_ratio`, `telemetry_overhead_pct`.

## 2. `kernels-ggml` `5c758e64` Canonical `no_turbo=0` VNNI & Probe Check (`D-04` Decision: `INTERIM_RETAINED`)

Raw artifact: `scratch/z10b-results/b6/kernels_vnni_no_turbo0_eval.json` (all 3 `rc=0`, `cpu_pk=59–61°C`, `gpu_pk=53.7–54.1°C`, `nvml_power_glitch_samples=0`; `ENVIRONMENT_DRIFT`: `gpu.enforced_power_limit_w 60W -> 80W -> 90W` noted above).

| Suite | Label | Result | Key Readings |
|---|---|---|---|
| `test_zwaan_z10b_kernels` (`ZWAAN_TEST_LIVE_GPU=1`) | `VERIFIED_SYNTHETIC` + live HW probe | `69 PASS, 0 FAIL` (`drift=60->80W`) | `zwaan.hw_probe.v1`: `pinned_h2d=3.0038 GB/s`, `pinned_d2h=3.2404 GB/s`, `pageable_h2d=2.8086`, `pageable_d2h=2.4397`, `lat_4k=7.592/7.093 us`, `ddr_peak=31.6832 GB/s @ 4T` (`15.20 @ 1T`, `30.65 @ 8T`) |
| `test_zwaan_z10b_d04_d10_base` (unmodified `ggml-base`) | `VERIFIED_SYNTHETIC` | `33 PASS, 0 FAIL` (`pkg_throttle_d=1`) | `cos_sc_vs_f32=0.99999340`, `mad=3.576e-07`; `N=1`: **`0.0743 ms`** vs `cpu_repack=0.0858 ms` (`raw=0.1126 ms`); `N=8`: `0.1537 ms` vs `0.1401 ms` (`raw=0.3532 ms`) |
| `test_zwaan_z10b_d04_d10_pr33386` (patched baseline) | `VERIFIED_SYNTHETIC` | `33 PASS, 0 FAIL` (`pkg_throttle_d=0`) | `cos_sc_vs_f32=0.99999340`, `mad=3.576e-07`; `N=1`: `0.0648 ms` vs `cpu_repack=0.0602 ms` (`raw=0.0788 ms`); `N=8`: `0.1518 ms` vs `0.1127 ms` (`raw=0.3005 ms`) |

**Gatekeeper Verdict for `D-04` (`pr33386` removal):** **`REJECT` (keep `pr33386` `INTERIM_RETAINED`)** — parity passes (`33/33`), and `ZwaanBlockQ4_0x8` beats unmodified `base` at `N=1`, but trails `base` at `N=8` (`1.10×`) and trails `pr33386` at `N=1` (`1.08×`) and `N=8` (`1.35×`), and lacks `CMakeLists`/graph wiring, `Q4_K`/`Q2_K` native paths, and real-model D-11 Experiment C (`swap_delta==0`).
