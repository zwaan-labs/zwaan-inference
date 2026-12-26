# Benchmarks, Security, Contributing, Provenance & Migration (Z10-B.7 Items #15–#17, #19–#21)

> **Source baseline:** `sprint/z10b-integrated` @ `61c1824`.  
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
  - **Overall `D-04` verdict:** Synthetic kernel gate **`PASS`**; `pr33386` removal remains **`INTERIM_RETAINED`** pending graph wiring, `Q4_K`/`Q2_K`, and real-model `D-11` Exp C.
- **`cpp-engine` B.2 matched A/B/A (`65849de0` vs `b9894d9c`, `swap_delta=0.0 MiB`):**
  - `qwen25_05b_gpu_z7` (`VERIFIED_REAL_MODEL`): **`PASS`** (`Δ dec=-0.003%`, `Δ pp=+0.440%`, `RSS +0.15 MiB`, `VRAM 0.0`, `tok_eq=True`).
  - `olmoe_gpu_z7` (`VERIFIED_REAL_MODEL`): **`PASS`** (`Δ dec=+0.006%`, `Δ pp=-0.535%`, `RSS -0.03 MiB`, `VRAM 0.0`, `tok_eq=True`).
  - `Z10B-02` `attach_1024` (`VERIFIED_SYNTHETIC`): **`PASS`** (`0.009 ms`, `297/0`).
  - `qwen35_08b_gpu_z7` (`A2` `95°C` abort — **do NOT cite unbracketed `B1` vs `A1` `+23.295%` PP as confirmed speedup!**), `olmoe_moe_cpu_z7`, `olmoe_moecpu_lfu_512`, `gemma4_e4b` `ZWAAN_PLE_CONT=auto`: `THERMAL_ABORTED / NOT_TESTED`.

### 2.3 Integrated B.6 Final Suite (`sprint/z10b-integrated` @ `61c1824`)

- `[PENDING_B6_INTEGRATED]` Final integrated build/test counts (`threadpool` `79/0`, `z10b_kernels`, `d04_d10`, `z2_boundary` `timeout 360`, `c99_abi`, `z8_*`, `z9_mgpu`, `cargo test`, `verify_provenance`, `generate_sbom`).
- `[PENDING_B6_INTEGRATED]` Matched Stage 4 integrated before/after (`qwen2.5-0.5b`, `Qwen3.5-0.8B`, `olmoe-1b-7b`) + `z8_eval_metrics` quality parity.
- `[PENDING_B6_INTEGRATED]` `D-11` Experiments A–D (13 metrics + 6-factor falsifiable sequential-repacking verdict).
- `[PENDING_B6_INTEGRATED]` `#39` 2K–16K+ long-context state reuse (`8%` vs `100%` amortized economics) & `BENNY-9.3` live status.

---

## 3. Security, Resource Safety, License & Provenance (#17, #20)

- **Core License:** `Apache-2.0` (`LICENSE` untouched; *Free Engine, Paid Expertise* — zero paywalls, zero license keys, zero telemetry/phone-home SDKs, `0` secret regex hits).
- **Supply Chain (`Z10-B.5`):** `NOTICE` (GGML/llama.cpp `1579b02` MIT, interim `pr33386` `MrDiyaRoy` MIT + `SHA-256 9b1f8482...`, 146 crates.io Rust deps, 0 Python runtime deps), `REUSE.toml` + `.reuse/LICENSES/{Apache-2.0,MIT}.txt` (`929/929` tracked files), root `deny.toml` (synced w/ `rust/deny.toml`), `SECURITY.md` synced to `0.1.0-beta.5`/`0.1.0b5`, `MANIFEST.in` complete, 4 digest-pinned `docker/Dockerfile.*` (builds `NOT_TESTED`), stdlib `tools/packaging/{verify_provenance.py,generate_sbom.py}` (deterministic CycloneDX 1.5 + SPDX 2.3; pin `SOURCE_DATE_EPOCH`).
- **CUDA linkage audit:** Local CUDA `13.5.79` `libggml-cuda.so` verified dynamic-only (`62` UND `@libcudart.so.13`, `0` static `cudart`, `GGML_STATIC=OFF`); release CUDA `12.8` wheel & Windows DLL `NOT_TESTED` locally.
- **Tag signing / attestations:** `0/32` existing tags signed; Sigstore/`actions/attest-build-provenance` + split ruleset `29885886` staged for maintainer-approved RC/GA (`docs/security/b5-security-provenance-report.md`).
- **Resource safety (`D-11`):** Zero OS cache drops, swap disabling, `sysctl`/power/turbo tampering, or foreign PID kills. Verbatim caveat: *"A sampled measurement is not proof that a resource floor was continuously maintained."*

---

## 4. Developer, Contributor & Migration Notes (#19, #21)

- **Common Verification Gate (every code PR):** `LC_ALL=C` exact `47/47` `T zwaan_*` ABI match; `ZERO_LIBLLAMA` / `ZERO_LIBGOMP`; `0` new GGML patches; `<1000L` hard ceiling (target `<800L`); `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`; `ctest` + ASan/UBSan; `verify_provenance.py` + `generate_sbom.py --self-test`; zero `Co-Authored-By` trailers.
- **Contributor docs:** [`CONTRIBUTING.md`](../../CONTRIBUTING.md) · [`AI_POLICY.md`](../../AI_POLICY.md) · [`AGENTS.md`](../../AGENTS.md) · [`CODE_OF_CONDUCT.md`](../../CODE_OF_CONDUCT.md) · [`GOVERNANCE.md`](../../GOVERNANCE.md).
- **Migration & Changelog:** Legacy `ARGUS` / `llama-server` migration: [`docs/development/migration-from-argus.md`](../development/migration-from-argus.md) and [`docs/MIGRATION_v2.2.md`](../MIGRATION_v2.2.md). Release history: [`CHANGELOG.md`](../../CHANGELOG.md) *(frozen during B.7; updated only at maintainer-approved release cut)*.
