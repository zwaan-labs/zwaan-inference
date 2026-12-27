# Z6 Sprint Summary (Z6.1–Z6.7 & Closure)

- **Integrated `origin/main`:** `293fc970dea704ac914d0bfaf90a1c95f647404c` (PR `#100`, tree `be6700881e77d341d9e078c07201e8905cc24934`; base code commit `7b25ce6561a61928050820ffd9e62853007370e4`)
- **Full report & provenance:** [`docs/measurements/z6-final-report/REPORT.md`](../measurements/z6-final-report/REPORT.md)
- **Status:** Z6 scope frozen and closed (PR `#100` merged at `293fc970`). Preparing `v0.1.0-beta.5` release cut (tag/publish gated by RC freeze).

## 1. Architecture & Optimization Arc

| Phase | PR / Commit | Key Capability Delivered |
|---|---|---|
| Z6.1 | `#84` (`ae6900b0`) | Adaptive execution, zram-aware admission, routing ring, OLMoE pretokenizer fix |
| Z6.2 | `#89` (`6cfc4a04`) | Expert residency, split-tier MoE decode, audit closure |
| Z6.3 | `#90` (`4ba69c22`) | SWA ring KV, fused split-decode, adaptive prefill, ExpertCache prefill reuse |
| Z6.4 | `#91` (`341a2c33`) | Verified ISA probe, P-core affinity, parallel `CPU_REPACK`, mixed KV dtype (`hd>256`), MIT PR `#33386` patch |
| Z6.5 | `#92` (`cd05e13b`) | Storage-backed PLE row cache, sorted `pread` I/O, hybrid Qwen4 split decode |
| Z6.6 | `#95` (`72d65bdb`) | Refault-PSI guard, `MADV_COLD` + `MemFree`-gated repack reclaim (A2), hybrid IO zero-clear (`initcheck` `280 -> 0`) |
| Safety Telemetry | `#97` (`6b38a646`) | Dynamic runtime-matched memory safety floors (`safety_floor.rs`) & `nootxlm` extension notes |
| Z6.7 | `#98` (`e57ead51`) | Zero-patch persistent per-context CPU thread pool (`poll=5`, adaptive `poll=0` at `n >= logical_cores`) |
| Issue `#96` | `#99` (`7b25ce65`) | Shared multi-candidate adaptive placement, policy-gated `q8_0` KV candidacy, `bench_report` unification |

## 2. Headline Verified Outcomes (`4 GB` RTX 3050 Ti / `31.12 GiB` DDR4 / `-DGGML_OPENMP=OFF`)

- **`Gemma-4-26B Q4_0`:** `nootxlm` `23.756` (`26.249` A2, `+31.5%` vs its own `R.span_med=19.955` in unbundled `stab_gates/gemma26_nootxlm_summary.json`) vs `llama.cpp` `19.081` (`+24.5%`); `19/19` sweep through `32K` (`llama.cpp` OOMs at `8K`). Z6.7 persistent thread pool (`rp=0, ec=400`, zero `libgomp`) hits **`32.97–33.34` span (mean `33.110`) / `33.93–34.42` warm** (**`+33.2%`** mean vs `OMP=OFF`, **`+6.1%`** mean vs GCC `libgomp`).
- **`Qwen4-35B-A3B Q4_K_M`:** Z5 `0.53 tok/s` -> **`15.13 tok/s`** (`Z6.6`, `1,934 MiB` / `1.89 GiB` lower RSS than `llama.cpp`, `4.89 MiB` warm SSD read at `c4096_p512`), **`16.10 tok/s`** warm (`Z6.7`). Honest CUDA OOM at `32K`.
- **`OLMoE-1B-7B Q2_K`:** GPU `205.515–208.19 tok/s`, `p512` `2,265.7–2,305.2 pp`; `moe-cpu` `49.67 -> 63.79/64.57` (`+28.4%` vs `T0`, `+6.7%` vs `libgomp`), `184.80` with `ec=1024`.
- **Dense regressions:** `Gemma-4-E4B` `44.38 -> 49.98` (`+12.6%`), `Qwen3.5-0.8B` `168.5`, `Qwen2.5-0.5B` `334.6` GPU / `57.6` CPU; zero regressions.
- **Safety & ABI:** `47` `T zwaan_*` ABI symbols set-identical (`LC_ALL=C` sorted), `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, zero new GGML patches *(reconciled in Z10-B/Z10-F: local Z6 benchmarks ran against unpatched `ggml-base`, while pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch` remains `INTERIM_RETAINED` in CI/release CPU builds and `scripts/build_backend.sh:162` under `D-04`/`Z10B-40`)*, `6/6` bit-exact `0.0` Z6.7 logit parity (`n_pos=1`; separate `n_pos=32` suites in `quality_results.jsonl`/`issue96_q8_kl_ppl.jsonl`), `5/5` post-merge `main` CI green (Linux, Windows MSVC+CUDA 12.8, macOS ARM64/x86_64 + cross-platform parity).

## 3. Physical Bottlenecks & Remaining Tech Debt

- **Physical bottlenecks:** `4 GB` VRAM caps `ec_cap` (~`400–490` slots) and forces `Qwen4` `32K` OOM; `4`-core Ice Lake + `36.7 GB/s` DDR4 + PCIe H2D/D2H currently keep `Gemma-4-26B` below the `40 tok/s` / `500 tok/s` **unmet Z6 stretch targets on this reference host (not mathematical impossibility)**; `12.25 GiB` anonymous `CPU_REPACK` triggers swap/readiness breaches under cold load or `8 GiB` pressure on `31 GiB` Linux with `vm.swappiness=100` / MGLRU — keeping `ZWAAN_CPU_REPACK` **default OFF** is empirically validated.
- **Key tech debt (`[backlog-note]`):**
  - `zwaan bench --share` (`native_inprocess`) refuses `OLMoE` `hetero_moe` (`G3 dense native runtime`).
  - `telemetry.rs` (`1192L`) exceeds `<1000L`; 10 additional Rust/C++ files sit at `812–954L`.
  - `ContextParams::default()` (`types.rs:301-302`) hardcodes `4/8`; `bench_report/mod.rs:354` checks `"backend"` vs `native.rs:455` `"backend_name"`.
  - P3 cgroup v2 `effective_free_bytes()` `cg_free == 0` ambiguity; dynamic SMT cap & flat-CPU `poll` evaluation; `workers[0]` affinity persistence; `cond_broadcast`/cache-line sharing; Windows >64 CPU & macOS affinity no-ops.
  - Sanitizer gaps to close on fresh low-swap host: `initcheck_gemma` (`ec_active=1`), full `shrink` `racecheck`, `memcheck_qwen4` (`hs=1`), and local CUDA `12.8` check.
  - OLMoE routing step-index alignment; pre- vs post-CUDA-init VRAM delta (`-87.9 MiB`) visibility.

## 4. Z7 GO / NO-GO

**`GO for Z7`** — Z6 closure merged at `293fc970` (recommended Z7 priorities: MoE native `bench --share` support, `telemetry.rs` modular split, remaining sanitizer coverage, `#45`/`#31`, and Issue `#96` disposition).
