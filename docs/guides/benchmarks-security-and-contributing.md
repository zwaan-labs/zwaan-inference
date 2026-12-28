# Benchmarks, Security, Contributing, Provenance & Migration (Z10-B.7 Items #15–#17, #19–#21)

> **Source baseline:** `0f5fc9d` (`0` GGML patches post-`f43162f`; historical Z10-B.6 `61c1824` snapshots preserved below).  
> **Key companion docs:** [`docs/benchmarks/nootxlm-matched-comparison-protocol.md`](../benchmarks/nootxlm-matched-comparison-protocol.md) · [`docs/measurements/z10b-baseline/power-profile-isolation.md`](../measurements/z10b-baseline/power-profile-isolation.md) · [`docs/measurements/z10b-validation/b6-live-results-summary.md`](../measurements/z10b-validation/b6-live-results-summary.md) · [`docs/security/b5-security-provenance-report.md`](../security/b5-security-provenance-report.md) · [`docs/security/counsel-checklist.md`](../security/counsel-checklist.md).

---

## 1. Benchmark Methodology & Reproducibility (#15)

- **Protocol (`#38`, zero duplication):** Zwaan extends the existing `nootxlm`-attributed 6-session alternating `Z,R,Z,R,Z,R` methodology in [`docs/benchmarks/nootxlm-matched-comparison-protocol.md`](../benchmarks/nootxlm-matched-comparison-protocol.md) with **`D-11` Sequence Validation Experiments A–D** (A: accumulated pressure `>=3` cold starts; B: controlled recovery w/ explicit timeout failure; C: matched-capacity repacking; D: 8 mixed workload transitions), **13 sequence metrics** (measured / estimated / unavailable separated), and raw/failed/aborted retention.
- **4-Stage Hardware-Config Isolation (NEVER mix stages or attribute hardware deltas to Z10-B software!):**
  - **Stage 1 (`low-power`):** Pre-2026-12-26 reports; unrecorded sysfs settings explicitly marked **`UNKNOWN (pre-2026-12-26 low-power profile)`**.
  - **Stage 2 (`no_turbo=1 @ 3.1 GHz`, `a47c38f5`):** Archived **`INVALIDATED_ENV_TRANSITION`**.
  - **Stage 3 (`no_turbo=0 @ 4.4 GHz`, pre/mid-Dynamic Boost, `2e9275de`/`594511ff`):** Archived **`INVALIDATED_ENV_TRANSITION`** (caught live `60 -> 80 -> 90 W` shift).
  - **Stage 4 (SOLE CANONICAL BASELINE, `env_telemetry_final_dynamic_boost.json`):** `platform_profile=performance`, `ACAD=1`, `nvidia-powerd=active/enabled` (Dynamic Boost `60 W default / 80–90 W dynamic / 90 W max`), `governor=powersave`, `EPP=performance`, `no_turbo=0` (`4400000 kHz`), RAPL `PL1=60W/PL2=64W` (`energy_uj=UNAVAILABLE`), RTX 3050 Ti driver `620.85.02`, `maximum_external_cooling` (`fan_rpm_sysfs=UNAVAILABLE`).
- **Thermal & telemetry gates (never weakened):** Pre-run cooldown `GPU < 75°C` / `CPU <= 65°C` target (`< 80°C` ceiling); abort `GPU >= 90°C` / `CPU >= 95°C`; taint `GPU >= 92°C` or HW/SW thermal slowdown; NVML `> 2.0 * power.max_limit` (`> 180W`) glitch filter (raw count preserved).
- **Attribution:** Credit **`nootxlm`** (matched methodology, sequence-condition hypothesis, controlled recovery experiment, observed-vs-enforced safety distinction), **Benny Labs** (`BENNY-9.3` expert-residency methodology), **Shifu / `project-zero`** (MIT study, GPL/LGPL `lut_mm` excluded), **`MrDiyaRoy`** (upstream PR `#33386` MIT `Q4_0` repack base), and **`@Alias4D`** (Windows `beta.5` 32K `q4_0` EOS report `#96`).

---

## 2. Verified Stage 4 Benchmark Results (#16)

> **Precision note (verifier `#49`):** Observed Dynamic Boost `>60W` intervals on Stage 4 baselines spanned **`0.543–0.771 s` (`3–4` samples)**, not `>=1.0 s` continuous. All `swap_delta` values on completed cells are `0.0 MiB`.

### 2.1 Stage 4 `b9894d9c` Canonical Hardware Baseline (`5/8 OK`, `3/8 THERMAL_ABORTED`)

| Cell | Stage 4 Dec / PP (`tok/s`) | Δ vs Stage 1 *(HW/confounder!)* | `>60W` Observed? | CPU/GPU Peak (°C) | Label / Status |
| --- | ---: | ---: | --- | ---: | --- |
| `qwen25_05b_gpu_z77_z9` | `344.006 / 6,982.08` | `+2.19% / +1.24%` | `NOT_OBSERVED` (`29.63W`) | `65 / 58.84` | `VERIFIED_REAL_MODEL` (`OK`) |
| `qwen25_05b_gpu_z7` | `340.512 / 13,074.10` | `+2.31% / -5.96%` | `OBSERVED` (`0.771s, 73.48W`) | `78 / 63.09` | `VERIFIED_REAL_MODEL` (`OK`) |
| `qwen35_08b_gpu_z7` | `172.728 / 8,139.18` | `+4.02% / +0.14%` | `OBSERVED` (`0.543s, 74.79W`) | `75 / 64.22` | `VERIFIED_REAL_MODEL` (`OK`) |
| `olmoe_gpu_z7` | `221.113 / 2,628.35` | `+8.15% / +10.65%` | `OBSERVED` (`0.556s, 84.22W`) | `85 / 66.03` | `VERIFIED_REAL_MODEL` (`OK`) |
| `olmoe_moe_cpu_z7` | `65.579 / 167.60` | `+5.32% / +0.10%` | `NOT_OBSERVED` (`43.68W`) | `94 / 58.84` | `VERIFIED_REAL_MODEL` (`OK`) |
| `qwen25_05b_cpu_z7`, `gemma4_e4b` (`ngl=21`*), `gemma4_26b_moe_cpu` | — | — | `NOT_OBSERVED` | `95–96°C` | `NOT_TESTED` (`THERMAL_ABORTED`) |

*\*`gemma4_e4b` Stage 1→4 also includes `bc24f90` (`#52` shared-KV row pruning) — never attribute that PP jump to Dynamic Boost.*

### 2.2 Stage 4 Verified Z10-B Component A/B (`kernels-ggml` `832d678` + `cpp-engine` B.2 `65849de0`)

- **`ZwaanBlockQ4_0x8` (`832d678`, `VERIFIED_SYNTHETIC`, `36/0`, `mad=3.576e-07`):**
  - vs unmodified `ggml-base`: `N=1` `0.0575` vs `0.0733 ms` (**`1.27×`**), `N=4` `0.0754` vs `0.0902` (**`1.20×`**), `N=8` `0.1014` vs `0.1359` (**`1.34×`**).
  - vs patched `pr33386`: `N=1` `0.0572` vs `0.0595 ms` (**`1.04×`**), `N=4` `0.0755` vs `0.0922` (**`1.22×`**), `N=8` `0.1045` vs `0.1148` (**`1.10×`**).
  - **Overall `D-04` verdict (historical Z10-B.6 note):** Synthetic kernel gate **`PASS`**; `pr33386` was subsequently **removed in `f43162f`** after Wave B & Wave 3A confirmed zero regression on unmodified GGML `1579b02` (`0` GGML patches).
- **`cpp-engine` B.2 matched A/B/A (`65849de0` vs `b9894d9c`, `swap_delta=0.0 MiB`):**
  - `qwen25_05b_gpu_z7` (`VERIFIED_REAL_MODEL`): **`PASS`** (`Δ dec=-0.003%`, `Δ pp=+0.440%`, `RSS +0.15 MiB`, `VRAM 0.0`, `tok_eq=True`).
  - `olmoe_gpu_z7` (`VERIFIED_REAL_MODEL`): **`PASS`** (`Δ dec=+0.006%`, `Δ pp=-0.535%`, `RSS -0.03 MiB`, `VRAM 0.0`, `tok_eq=True`).
  - `Z10B-02` `attach_1024` (`VERIFIED_SYNTHETIC`): **`PASS`** (`0.009 ms`, `297/0`).
  - `qwen35_08b_gpu_z7` (`A2` `95°C` abort — **do NOT cite unbracketed `B1` vs `A1` `+23.295%` PP as confirmed speedup!**), `olmoe_moe_cpu_z7`, `olmoe_moecpu_lfu_512`, `gemma4_e4b` `ZWAAN_PLE_CONT=auto`: `THERMAL_ABORTED / NOT_TESTED`.

### 2.3 Integrated B.6 Final Suite (`sprint/z10b-integrated` @ `61c1824` vs `b9894d9c` — Pure Software Delta)

Full report: [`docs/measurements/z10b-validation/b6-integrated-final-report.md`](../measurements/z10b-validation/b6-integrated-final-report.md) (`drift=OK`, `0` NVML glitches, `swap_delta=0.0 MiB` on completed cells, `ΔVRAM=0.0 MiB`, `tok_eq=True`). **Hardware delta separation:** Stage 1→4 `+2.19%..+8.15%` belongs solely to hardware config (§2.1), never Z10-B software. Short single-trial Stage 4 calls peaked `13.71–60.46 W` (`>60W` bursts `0.543–0.771 s` / `3–4` samples observed only in B.0 3-trial baseline; continuous `>=1.0 s` `>60W` remains **`NOT_TESTED`**).

- **Build / ABI / tests (`VERIFIED_SYNTHETIC`):** CMake `132/132` (`0` err, unmodified `ggml-base`), `47/47` `LC_ALL=C` exact C ABI, `ZERO_LIBLLAMA`/`ZERO_LIBGOMP`/`corrupt_seq_byte_for_test` absent; **`20/20` C++ suites green** (`c99_abi` `PASS`, `cpu_isa 24/0`, `cpu_threadpool 79/0`, `z10b_kernels` live GPU `69/0` [`ddr_peak=41.5078 GB/s @ 4T`], `z10b_d04_d10 36/0`, `expert_cache` [`actions=6/6 events=8/8 max_eval_ns=244`], `z72_paged_kv 530/0` [`attach_1024=0.009 ms`], `paged_kv 485/0`, `z2_boundary` [`neg_detected=6/6 kv_byte_violations=0 rows=99`], `z2_integration 1043/0`, `z9_mgpu 142/0`, `z8_tokenizer 323/0`, `z8_format_quant 154/0`, `z8_arch_expansion 86/0`, `z4_hybrid 327/0`, `z4_hetero_kv 10/0`, `z43_moe_qsa --only-qsa 231/0`, `prefill_opt` `PASS`, `repack_loader 101/0`, `repack_rollback 214/0`); `cargo fmt`/`clippy -D warnings` `PASS`, `cargo test --workspace` **`216 passed, 0 failed, 8 ignored`**; `verify_provenance.py` `7/7` (`977` files, `0` err, `6` neg), `generate_sbom.py --self-test` `PASS` (`149` crates, `0` py deps, `pr33386` SHA `9b1f8482839d`).
- **Stage 4 matched A/B/A (`VERIFIED_REAL_MODEL`, `4/4 PASS` — parity-neutral / non-regressing; do NOT cite `A2`-dipped/warmed medians as software speedups!):**
  - `qwen25_05b_gpu_z77_z9`: **parity-neutral / non-regressing** (`A1/B1/A2`: `337.36 / 343.53 / 306.50` dec, `8014.9 / 8393.1 / 6988.0` pp; `A2` dipped; vs `A1` alone: **`+1.83% / +4.72%`**, `RSS +0.21 MiB`, `VRAM 0.0`, `tok_eq=True`).
  - `qwen25_05b_gpu_z7`: **parity-neutral** (`Δ dec=+0.02%`, `Δ pp=+0.51%`, `RSS +0.36 MiB`, `VRAM 0.0`, `tok_eq=True`).
  - `qwen35_08b_gpu_z7`: **parity-neutral / non-regressing** (`A1/B1/A2`: `175.67 / 175.01 / 172.41` dec, `8490.5 / 8436.2 / 7025.2` pp; `A2` warmed `82°C/pkg_d=7`; vs `A1` alone: **`-0.38% / -0.64%`**, `RSS +0.18 MiB`, `VRAM 0.0`, `tok_eq=True`).
  - `olmoe_gpu_z7`: **parity-neutral** (`Δ dec=+0.06%`, `Δ pp=+0.37%`, `RSS +0.29 MiB`, `VRAM 0.0`, `tok_eq=True`).
- **`D-11` sequence validation (`nootxlm` credit, Stage 4 historical `61c1824`):** Exp A `3/3 PASS` (`sw_pk=0.0`, `hdrm=25714.13 MiB`, `viol=0/0`, `dec=[337.35, 342.03, 341.64]`); Exp B `3/3 PASS` (`rec=0.06 ms`, `sw_pk=0.0`, `hdrm=25723.28 MiB`, `dec=[338.42, 341.80, 340.32]`); Exp C `1/3 FAIL` *(thermal: `default` `OK` `111.32/174.98` `94°C`; `repack_off`/`repack_on` aborted `96.0°C`, `sw_d=0.0`, `0` mem/swap failure; `pr33386` later removed in `f43162f` after Colab SM75 Wave B/3A)*; Exp D: `#1/#2/#3/#4/#6 PASS`, `#5/#7 NOT_TESTED`, `#8 HARDWARE_BLOCKED`.
- **`#39` `2K–32K` state reuse & `BENNY-9.3`:** Cold `qwen2.5-0.5b` GPU (`VERIFIED_REAL_MODEL`, `sw_d=0.0`): `2K` `335.68/15307.8` (`ttft 33.45 ms`, `kv 24 MiB`), `8K` `321.44/13955.6` (`146.75 ms`, `96`), `16K` `320.82/13910.8` (`147.22 ms`, `192`), `32K` `320.69/13459.6` (`152.16 ms`, `384`). `ANALYTICAL` amortized economics: `8%` `1.08×`, `100%` `9.41–42.65×`. `64K`: **`NOT_TESTED`**. `BENNY-9.3`: disjoint SHA-256 sets verified (`profile feea918b`, `in_domain 0da59a11`, `out_of_domain b8f78f73`); live MoE-CPU sweep **`NOT_TESTED`** under `95°C` gate.

---

## 3. Security, Resource Safety, License & Provenance (#17, #20)

- **Core License:** `Apache-2.0` (`LICENSE` untouched; *Free Engine, Paid Expertise* — zero paywalls, zero license keys, zero telemetry/phone-home SDKs, `0` secret regex hits).
- **Supply Chain (`Z10-B.5` -> `0f5fc9d`):** `NOTICE` (GGML/llama.cpp `1579b02` MIT, `0` GGML patches after `f43162f` removed `pr33386`, 146 crates.io Rust deps, 0 Python runtime deps), `REUSE.toml` + `.reuse/LICENSES/{Apache-2.0,MIT}.txt` (`977` files at `61c1824`; `1129/1129` at `c27d79f`), root `deny.toml` (synced w/ `rust/deny.toml`), `SECURITY.md` synced to `0.1.0-beta.5`/`0.1.0b5`, `MANIFEST.in` complete, digest-pinned `docker/Dockerfile.*` (CPU smoke `PASS`), stdlib `tools/packaging/{verify_provenance.py,generate_sbom.py}` (deterministic CycloneDX 1.5 + SPDX 2.3; pin `SOURCE_DATE_EPOCH`).
- **CUDA linkage audit:** Local CUDA `13.5.79` `libggml-cuda.so` verified dynamic-only (`62` UND `@libcudart.so.13`, `0` static `cudart`, `GGML_STATIC=OFF`); release CUDA `12.8` wheel & Windows DLL `NOT_TESTED` locally.
- **Tag signing / attestations:** `0/32` existing tags signed; Sigstore/`actions/attest-build-provenance` + split ruleset `29885886` staged for maintainer-approved RC/GA (`docs/security/b5-security-provenance-report.md`).
- **Resource safety (`D-11`):** Zero OS cache drops, swap disabling, `sysctl`/power/turbo tampering, or foreign PID kills. Verbatim caveat: *"A sampled measurement is not proof that a resource floor was continuously maintained."*

---

## 4. Developer, Contributor & Migration Notes (#19, #21)

- **Common Verification Gate (every code PR):** `LC_ALL=C` exact `47/47` `T zwaan_*` ABI match; `ZERO_LIBLLAMA` / `ZERO_LIBGOMP`; `0` new GGML patches; `<1000L` hard ceiling (target `<800L`); `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`; `ctest` + ASan/UBSan; `verify_provenance.py` + `generate_sbom.py --self-test`; zero `Co-Authored-By` trailers.
- **Contributor docs:** [`CONTRIBUTING.md`](../../CONTRIBUTING.md) · [`AI_POLICY.md`](../../AI_POLICY.md) · [`AGENTS.md`](../../AGENTS.md) · [`CODE_OF_CONDUCT.md`](../../CODE_OF_CONDUCT.md) · [`GOVERNANCE.md`](../../GOVERNANCE.md).
- **Migration & Changelog:** Legacy `ARGUS` / `llama-server` migration: [`docs/development/migration-from-argus.md`](../development/migration-from-argus.md) and [`docs/MIGRATION_v2.2.md`](../MIGRATION_v2.2.md). Release history: [`CHANGELOG.md`](../../CHANGELOG.md) *(frozen during Z10-F; updated only at maintainer-approved release cut — see proposed [`v0.1.0-draft.md`](../releases/v0.1.0-draft.md))*.
