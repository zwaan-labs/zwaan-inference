# Z10-B.6 Full Integrated Validation Report (`sprint/z10b-integrated @ 61c1824`)

> **Integrated Tree Tested (read-only):** `sprint/z10b-integrated @ 61c1824ce8e952f00f264582309ecb6343952d0c`  
> **Stage 4 Canonical Baseline Ref:** `b9894d9c` (`ab5ef33`, `scratch/z10b-results/b0/env_telemetry_final_dynamic_boost.json`: `performance`, `ACAD=1`, `nvidia-powerd=active/enabled`, Dynamic Boost `60 W default / 80–90 W dynamic / 90 W max`, `no_turbo=0 @ 4.4 GHz`, `maximum_external_cooling`, `fan_rpm_sysfs=UNAVAILABLE`, `energy_uj=UNAVAILABLE`)  
> **Safety Gates Intact:** Cooldown `GPU < 75°C / CPU <= 65°C`, abort `GPU >= 90°C / CPU >= 95°C`, taint `GPU >= 92°C` or HW/SW thermal slowdown; zero OS mutations; `hw_lock.sh` enforced.  
> **Hardware vs Software Delta Separation:** Stage 1 (`low-power [UNKNOWN]`) -> Stage 4 (`Dynamic Boost`) hardware deltas are isolated solely in [`../z10b-baseline/power-profile-isolation.md`](../z10b-baseline/power-profile-isolation.md) (`+2.19%` to `+8.15%` decode on unmodified `b9894d9c`). All deltas in Section 2 compare `61c1824` vs `b9894d9c` on identical locked Stage 4 hardware (`drift=OK`, `0` NVML glitches).  
> **D-11 Invariant:** *"A sampled measurement is not proof that a resource floor was continuously maintained."*

## 1. Integrated Build, ABI, Linkage, Rust & Provenance Gates

Logs: `scratch/z10b-results/b6/integrated/step1_{cmake_tests,rust_provenance}.log`.

| Check | Result | Label |
|---|---|---|
| CMake build (unmodified `ggml-base`, `-DZWAAN_BUILD_TESTS=ON`) | **`132/132` built, `0` errors** | `VERIFIED_SYNTHETIC` |
| Frozen C ABI (`LC_ALL=C` vs `abi_symbols_47.txt`) | **`47/47` exact `T zwaan_*` match** | `VERIFIED_SYNTHETIC` |
| Dynamic linkage / test hook leak | **`ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `corrupt_seq_byte_for_test` absent** | `VERIFIED_SYNTHETIC` |
| `test_zwaan_c99_abi` / `cpu_isa` / `cpu_threadpool` | **`PASS` / `24/0` / `79/0`** | `VERIFIED_SYNTHETIC` |
| `test_zwaan_z10b_kernels` (`ZWAAN_TEST_LIVE_GPU=1`) | **`69/0`** (`pinned_h2d=3.1228`, `pinned_d2h=3.2772`, `ddr_peak=41.5078 GB/s @ 4T`) | `VERIFIED_SYNTHETIC` + live probe |
| `test_zwaan_z10b_d04_d10` (`ZwaanBlockQ4_0x8` vs `ggml-base`) | **`36/0`** (`N=1: 0.0578 vs 0.0688`, `N=4: 0.0825 vs 0.0906`, `N=8: 0.1007 vs 0.1359 ms`) | `VERIFIED_SYNTHETIC` |
| `test_zwaan_expert_cache` (`Z10B-05b` D-11 boundary) | **`PASS`** (`actions=6/6 events=8/8 max_eval_ns=244`) | `VERIFIED_SYNTHETIC` |
| `test_zwaan_z72_paged_kv` / `paged_kv` (`Z10B-02` P4) | **`530/0` (`attach_1024=0.009 ms`) / `485/0`** | `VERIFIED_SYNTHETIC` |
| `test_zwaan_z2_boundary` (`timeout 360s`) / `z2_integration` | **`neg_detected=6/6 kv_byte_violations=0 rows=99` / `1043/0`** | `VERIFIED_SYNTHETIC` |
| `test_zwaan_z9_mgpu` / `z8_tokenizer` / `z8_format_quant` / `z8_arch_expansion` | **`142/0` / `323/0` / `154/0` / `86/0`** | `VERIFIED_SYNTHETIC` |
| `test_zwaan_z4_hybrid` / `z4_hetero_kv` / `z43_moe_qsa --only-qsa` / `prefill_opt` | **`327/0` / `10/0` / `231/0` / `PASS`** | `VERIFIED_SYNTHETIC` |
| `test_zwaan_repack_loader` / `repack_rollback` | **`101/0` / `214/0`** | `VERIFIED_SYNTHETIC` |
| `cargo fmt --check` / `cargo clippy --all-targets -- -D warnings` / `cargo test --workspace` | **`PASS` / `PASS` / `216 passed, 0 failed, 8 ignored`** | `VERIFIED_SYNTHETIC` |
| `verify_provenance.py` (+ `--self-test`) / `generate_sbom.py --self-test` | **`7/7 PASS` (`977` files, `0` err, `6` neg) / `PASS` (`149` crates, `0` py deps, `pr33386` SHA `9b1f8482839d`)** | `VERIFIED_SYNTHETIC` |

## 2. Stage 4 Matched Integrated A/B/A (`61c1824` vs `b9894d9c` — Pure Software Delta)

Raw artifact: `scratch/z10b-results/b6/integrated/wave4_integrated_b6.json`. All 4 cells: **`VERIFIED_REAL_MODEL`**, `drift=OK`, `0` NVML glitches, `swap_delta=0.0 MiB`, `Δ VRAM=0.0 MiB`, `tok_eq=True`. (`>60W` sustained: `NOT_OBSERVED` in these short single-trial calls [`peak 13.71–60.46 W`]; B.0 3-trial baseline observed `0.543–0.771 s` / `3–4` samples at `73.48–84.22 W`.)

| Cell | Verdict | `A1 / B1 / A2` Decode (tok/s) | `A1 / B1 / A2` PP (tok/s) | Gate `Δ dec / Δ pp` (vs median) | `Δ RSS / VRAM` (MiB) | `tok_eq` (SHA-16) | Note |
|---|---|---|---|---|---|---|---|
| `qwen25_05b_gpu_z77_z9` | **`PASS`** | `337.36 / 343.53 / 306.50` | `8014.9 / 8393.1 / 6988.0` | `+6.71% / +11.89%` | `+0.21 / 0.0` | `True` (`126b3d8cc5aef10e`) | `A2` dipped (`306.5`); vs `A1` alone: `+1.83% / +4.72%` |
| `qwen25_05b_gpu_z7` | **`PASS`** | `340.66 / 340.64 / 340.50` | `14293.8 / 14381.7 / 14322.8` | `+0.02% / +0.51%` | `+0.36 / 0.0` | `True` (`f5ae33a1006439db`) | Parity-neutral (`B1 pkg_d=4`) |
| `qwen35_08b_gpu_z7` | **`PASS`** | `175.67 / 175.01 / 172.41` | `8490.5 / 8436.2 / 7025.2` | `+0.56% / +8.75%` | `+0.18 / 0.0` | `True` (`a92f379bd930a64e`) | `A2` warmed (`82C, pkg_d=7`); vs `A1`: `-0.38% / -0.64%` |
| `olmoe_gpu_z7` | **`PASS`** | `220.64 / 220.82 / 220.71` | `2628.9 / 2634.0 / 2619.9` | `+0.06% / +0.37%` | `+0.29 / 0.0` | `True` (`54618cd13aa78a12`) | Parity-neutral (`GPU 64.8–66.5C`) |

*Unrun/thermal-blocked Stage 4 A/B cells (`THERMAL_ABORTED / NOT_TESTED` per #31):* `qwen25_05b_cpu_z7`, `gemma4_e4b_partial_ngl21_z7`, `gemma4_26b_moe_cpu_z7`, and `ZWAAN_PLE_CONT=auto` (see #54).

## 3. `#38` `nootxlm` + `D-11` Sequence Validation (`61c1824`, Stage 4, Credit: `nootxlm`)

Raw/aborted artifacts retained under `scratch/z10b-results/b6/integrated/d11/`.

| Experiment | Status | Ratio | `swap_pk` (MiB) | Min Headroom (MiB) | Viol. `obs/enf` | Watchdog | Completed Decode / Notes |
|---|---|---:|---:|---:|---|---:|---|
| **A** — Accumulated pressure (`3×` cold `qwen2.5-0.5b` GPU) | **`PASS`** | `3/3` (`1.0`) | `0.0` | `25714.13` | `0 / 0` | `0` | `[337.35, 342.03, 341.64]` tok/s (`VERIFIED_REAL_MODEL`) |
| **B** — Controlled recovery (`3×` `qwen2.5-0.5b` GPU) | **`PASS`** | `3/3` (`1.0`) | `0.0` | `25723.28` | `0 / 0` | `0` | `[338.42, 341.80, 340.32]` tok/s, recovery `0.06 ms` (`VERIFIED_REAL_MODEL`) |
| **C** — Matched-capacity repack (`olmoe` `moe-cpu`, `ec=400`, cold) | **`FAIL`** *(thermal)* | `1/3` (`0.3333`) | `0.0` | `25516.64` | `0 / 0` | `2` | `default` `OK` (`111.32 / 174.98`, `rss=2495.8 MiB`, `rp_anon=0`, `94C`); `repack_off` & `repack_on` aborted `96.0C` (`sw_d=0.0`). `ZwaanBlockQ4_0x8` standalone only (not yet wired to `Qwen2Runner` graph). |

*Unavailable D-11 metrics stay JSON `null` (`basis="unavailable"`):* `time_below_floor_ms`, `reclamation_efficiency_pct`, `residual_allocations_mib`, `fragmentation_ratio`, `telemetry_overhead_pct`.

**Experiment D — All 8 Mixed Workload Transitions:**
1. `repeated_same_model`: **`PASS`** (`343.48 -> 343.72 tok/s`, `sw_d=0.0`)
2. `architecture_switch` (`qwen2.5 -> qwen3.5`): **`PASS`** (`343.16 -> 175.69`, `vram 374->608`, `sw_d=0.0`)
3. `quantization_switch` (`q4_0 -> q4_k_m`): **`PASS`** (`328.09 -> 301.18`, `vram 374->416`, `sw_d=0.0`)
4. `short_to_long_context` (`512 -> 8192`): **`PASS`** (`343.55 -> 335.44`, `vram 374->470`, `sw_d=0.0`)
5. `serving_then_model_switch`: **`NOT_TESTED`** (Z7 covered structurally; deferred on Stage 4 host)
6. `failed_alloc_then_valid_workload` (`--vram-budget-mib 1 -> valid`): **`PASS`** (`rc=1` clean fail-closed, `sw_d=0.0` -> `OK 343.28 tok/s`)
7. `cancel_then_recovery`: **`NOT_TESTED`** (Z7 SSE abort soak covered `11.71 ms` reclaim)
8. `multi_gpu_placement_change`: **`HARDWARE_BLOCKED`** (single discrete RTX 3050 Ti)

**D-11 §6 Falsifiable Hypothesis Verdict:** On `olmoe` Exp C (`sw_d=0.0 MiB`), **no memory/swap failure occurred**; both aborts were CPU thermal-gate aborts (`96.0°C >= 95.0°C`). Historical `gemma-4-26B` sequential repacking failures cannot be reproduced under the intact `95°C` CPU gate (`THERMAL_ABORTED / NOT_TESTED`). **`pr33386.patch` remains `INTERIM_RETAINED` (`D-04`).**

## 4. `#39` `2K–64K` State-Reuse Suite & `BENNY-9.3` Status

Measured cold decode/prefill on `qwen2.5-0.5b` GPU (`VERIFIED_REAL_MODEL`, `swap_delta=0.0 MiB`); amortized economics combine live `ttft_ms` + `Z10B-02` `attach_1024=0.009 ms` (`ANALYTICAL`, warm step `3.5 ms`, restore `0.05 ms`).

| `n_ctx / pp` | Status | Decode / PP (tok/s) | Cold TTFT (ms) | KV / VRAM (MiB) | `8%` Amort. TTFT (Speedup, `ANALYTICAL`) | `100%` Amort. TTFT (Speedup, `ANALYTICAL`) |
|---|---|---|---:|---|---|---|
| `2048 / 512` | `OK` | `335.68 / 15307.8` | `33.45` | `24 / 392` | `31.06 ms` (`1.08×`) | `3.55 ms` (`9.41×`) |
| `8192 / 2048` | `OK` | `321.44 / 13955.6` | `146.75` | `96 / 470` | `135.31 ms` (`1.08×`) | `3.57 ms` (`41.13×`) |
| `16384 / 2048` | `OK` | `320.82 / 13910.8` | `147.22` | `192 / 574` | `135.75 ms` (`1.08×`) | `3.57 ms` (`41.26×`) |
| `32768 / 2048` | `OK` | `320.69 / 13459.6` | `152.16` | `384 / 782` | `140.29 ms` (`1.08×`) | `3.57 ms` (`42.65×`) |
| `65536` | `NOT_TESTED` | — | — | est. `768 / 3198 usable` | `PLANNED` (fits VRAM) | `PLANNED` |

- **`BENNY-9.3` (credit: Benny Labs):** Strictly disjoint 3-way SHA-256 prompt sets verified (`profile`: `feea918b...`, `in_domain`: `0da59a11...`, `out_of_domain`: `b8f78f73...`, `4` prompts each). Real `ARGETRC` trace replay passed in `test_zwaan_expert_cache`; live 4-way MoE-CPU sweep remains **`NOT_TESTED`** under the `95°C` CPU thermal gate.

## 5. External Hardware & Competitive Targets (`Z10B-50`, `Z10B-37`)

No paid Colab session was provisioned; `external-hw-and-competitors.md` remains current: `llama.cpp 1579b02` prebuilt oracle `AVAILABLE`; `FerrousLLM e0fa06a` unbuilt `NOT_TESTED`; `ik_llama.cpp` absent `NOT_TESTED`; Colab CLI installed (`sessions.json` empty) `NOT_TESTED`; multi-GPU / `8–80 GB` discrete / Apple Metal / AMD ROCm / Vulkan / `Qwen4 pp>2048` `HARDWARE_BLOCKED`; local CUDA `12.8` `NOT_TESTED`.

## 6. Key Safety & Policy Defaults

- `Q4_0` KV remains strictly `EXPERIMENTAL` and off by default; legacy naive dynamic LRU remains `NO-GO`; `meta_controller_enabled=false`, `ZWAAN_PLE_CONT` default OFF, `shadow_scratch_slots=0`, `ZWAAN_CPU_REPACK` default OFF; `pr33386.patch` remains `INTERIM_RETAINED` (`D-04`).
- Machine-readable JSON summary: [`b6-integrated-final-report.json`](b6-integrated-final-report.json).
