# Z10-B.6 Live Validation Summary (Stage 4 Dynamic Boost Canonical)

> **Canonical Environment Ref:** `scratch/z10b-results/b0/env_telemetry_final_dynamic_boost.json` (`platform_profile=performance`, `ACAD=1`, `nvidia-powerd=active/enabled`, Dynamic Boost `60 W default / 80–90 W dynamic / 90 W max`, `governor=powersave`, `EPP=performance`, `no_turbo=0`, `scaling_max_freq_khz=4400000`, RAPL `60W/64W`, RTX 3050 Ti `620.85.02`, `fan_rpm_sysfs=UNAVAILABLE`, `rapl energy_uj=UNAVAILABLE`).  
> **Safety Policy (#31):** Pre-run cooldown `GPU < 75°C / CPU <= 65°C`; intact abort gate `GPU >= 90°C / CPU >= 95°C`; taint `GPU >= 92°C` or HW/SW thermal slowdown; zero OS mutations.

## 1. Stage 4 Canonical `kernels-ggml` `832d678` Verification (`drift=OK`, `0` NVML glitches)

Raw artifact: `scratch/z10b-results/b6/kernels_832d678_stage4_eval.json` (all 3 `rc=0`, `cpu_pk=55–68°C`, `gpu_pk=54.3–54.8°C`).

| Suite | Label | Result | Parity / Key Readings |
|---|---|---|---|
| `test_zwaan_z10b_kernels` (`ZWAAN_TEST_LIVE_GPU=1`) | `VERIFIED_SYNTHETIC` + live HW probe | `69 PASS, 0 FAIL` (`cpu_pk=55°C`, `pkg_d=0`) | `zwaan.hw_probe.v1`: `pinned_h2d=3.1257 GB/s`, `pinned_d2h=3.2507 GB/s`, `pageable_h2d=3.0042`, `pageable_d2h=2.6934`, `lat_4k=7.630/7.010 us`, `ddr_peak=42.0987 GB/s @ 8T` (`22.62 @ 1T`, `38.52 @ 4T`) |
| `test_zwaan_z10b_d04_d10_base` (unmodified `ggml-base`) | `VERIFIED_SYNTHETIC` | `36 PASS, 0 FAIL` (`cpu_pk=59°C`, `pkg_d=4`) | `cos_sc_vs_f32=0.99999340`, `mad=3.576e-07`; `N=1`: **`0.0575`** vs `cpu_repack=0.0733` (**`1.27×`**) / `raw=0.0820`; `N=4`: **`0.0754`** vs `0.0902` (**`1.20×`**) / `raw=0.2171`; `N=8`: **`0.1014`** vs `0.1359` (**`1.34×`**) / `raw=0.2982 ms` |
| `test_zwaan_z10b_d04_d10_pr33386` (patched baseline) | `VERIFIED_SYNTHETIC` | `36 PASS, 0 FAIL` (`cpu_pk=68°C`, `pkg_d=3`) | `cos_sc_vs_f32=0.99999340`, `mad=3.576e-07`; `N=1`: **`0.0572`** vs `cpu_repack=0.0595` (**`1.04×`**) / `raw=0.0777`; `N=4`: **`0.0755`** vs `0.0922` (**`1.22×`**) / `raw=0.1697`; `N=8`: **`0.1045`** vs `0.1148` (**`1.10×`**) / `raw=0.3052 ms` |

- **Synthetic `D-04` kernel gate:** **`PASS`** (`ZwaanBlockQ4_0x8` beats both unmodified `ggml-base` and patched `pr33386` on all 3 shapes `N=1,4,8` with `mad=3.576e-07`).
- **Overall `D-04` `pr33386` removal gate:** **`INTERIM_RETAINED`** — pending `CMakeLists.txt` + `Qwen2Runner` graph wiring and real-model correctness + D-11 Experiment C (`swap_delta==0`) + matched real-model performance gates. (`pr33386` contains zero `Q4_K`/`Q2_K` hunks; unmodified `1579b02` already implements `block_q4_Kx{8,16}` / `block_q2_Kx{8,16}`.)

## 2. Archived Stage 3 Transitional Runs (`INVALIDATED_ENV_TRANSITION` — Do Not Cite as Final Baseline)

- Earlier commit `594511ff` (`d11_qwen25_gpu/` Exp A/B + `kernels-ggml` `5c758e64` eval) overlapped the live `60.0 -> 80.0 -> 90.0 W` Dynamic Boost transition before `nvidia-powerd` monitoring was wired. Preserved untouched under `scratch/z10b-results/b6/` as archived transitional records:
  - `d11_qwen25_gpu`: Exp A/B `2/3` OK (`swap_delta=0.0 MiB`, `r3` cleanly aborted at `CPU=95–96°C`).
  - `kernels_vnni_no_turbo0_eval.json` (`5c758e64`): `69/0` live GPU, `33/0` base, `33/0` pr33386 (`ENVIRONMENT_DRIFT` `60->80->90W` caught live).
