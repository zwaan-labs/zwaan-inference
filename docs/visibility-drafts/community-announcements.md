# Visibility Drafts — Community Announcements & Positioning (Z10-B.7 Items #26–#28)

> **DRAFTS ONLY — NEVER POST OR PUBLISH** without explicit maintainer approval (`D-08`).  
> Numbers synced to verified `docs/measurements/z10b-validation/b6-integrated-final-report.md` (`152dfe01` on `61c1824`, Stage 4 Dynamic Boost canonical). Do **not** publish without explicit maintainer approval!

---

## 1. Accurate Competitive Positioning Guardrails (#28)

- **State only what we physically measured:**
  - Verified native single-GPU/CPU runs on `i5-11300H` + `RTX 3050 Ti` 4 GB (`SM86`) against pinned `llama.cpp` `1579b02` only.
  - **Where Zwaan trails or is unverified:** single-shot cold/warm 1st-call prefill vs `1579b02` on `Qwen2.5-0.5B` (prior `G3-P` disclosure); `Qwen3.5-0.8B` SM86 decode gap (`Z10B-53`); `Q4_0` KV cache (`EXPERIMENTAL`, collapsed to `PPL 774.173` on `qwen2.5-q4_k_m`); `FerrousLLM` (`e0fa06a`) & `ik_llama.cpp` (`NOT_TESTED` locally — never cite unverified README numbers as comparisons); physical multi-GPU / multi-node (`HARDWARE_BLOCKED` / `NOT_TESTED` — Z9 is synthetic only); `pr33386` CPU repack patch (`INTERIM_RETAINED` under `D-04` — never claim zero GGML patches yet).
  - **Do NOT attribute hardware changes (`low-power -> performance + Dynamic Boost 60–90 W + no_turbo=0`) to Z10-B software.**
  - **Credit honestly:** `nootxlm` (matched benchmark protocol + `D-11` sequence-condition hypothesis, controlled recovery experiment & observed-vs-enforced safety distinction), Benny Labs (`BENNY-9.3`), Shifu/`project-zero`, `MrDiyaRoy` (PR `#33386` MIT), and `@Alias4D` (`#96` Windows report).

---

## 2. GitHub Discussions Draft (#26)

**Title:** `Zwaan Inference Z10-B Update — Sequence-Aware Safety, 4-Layer Decoupling & Honest Benchmark Isolation`

We just completed the Z10-B engineering pass on top of Z7.7, Z8, and Z9 (remaining strictly `Apache-2.0`, zero `libllama`, zero `libgomp`, frozen `47/47` C99 ABI):

- **Correctness & hard-ceiling splits (`B.1`):** Unified Rust/C++ memory/PSI thresholds (`1:1`), single-pass NVML polling, Optimus GPU selection fix, Python ctypes `47/47` ABI parity, `zwaand` fail-closed HTTP `400` validation (`num_ctx < 4096` and unsupported OpenAI params), Windows CUDA `12/13` DLL diagnostics, and `<1000L` splits across core Rust/C++/Python modules.
- **Algorithms & caching (`B.2`):** Linear-time `O(B·bs)` chained prefix attach (`attach_1024 = 0.009 ms`, ABA-guarded), fair-RR LFU promotion window, lazy `O(k)` decay, opt-in zero-alloc 9-policy `MetaAdaptiveExpertController` (default OFF; legacy naive dynamic LRU remains `NO-GO`), and persistent `MoESplitPrefillScratch`.
- **Format independence & patch exit track (`B.3`):** Unified `zwaan.hw_probe.v1` probe (`pinned H2D/D2H`, `4 KiB` latency, MT DDR sweep), standalone SafeTensors loader (`VERIFIED_SYNTHETIC`), and `ZwaanBlockQ4_0x8` native `Q4_0` AVX2/AVX-512/VNNI kernel (`36/0`, `mad=3.576e-07`, beats `base` `1.20–1.34×` and `pr33386` `1.04–1.22×` on synthetic microbench). `ggml-cpu-q40-repack-pr33386.patch` remains honestly **`INTERIM_RETAINED`** until graph wiring, `Q4_K`/`Q2_K`, and real-model `D-11` Exp C pass.
- **Sequence-aware safety (`B.4`, credit: `nootxlm`):** Shared `zwaan.d11_boundary.v1` across Rust and C++ modeling 8 sequence factors, 6 OS-safe actions, and 8 observed-vs-enforced safety distinctions (*"A sampled measurement is not proof that a resource floor was continuously maintained."*).
- **Supply chain (`B.5`):** `NOTICE`, `REUSE.toml` (`929/929` files at B.5 `e61f554f`; `977` at B.6 `61c1824`; `1000` at Z10-F base `e5c3b3f`), `deny.toml`, stdlib CycloneDX/SPDX SBOM generator, digest-pinned Dockerfiles, and `verify_provenance.py` in CI.
- **Integrated validation (`B.6`, `61c1824` vs `b9894d9c`):** `132/132` CMake, `20/20` C++ suites (`79/0` threadpool, `530/0` paged KV `attach_1024=0.009 ms`, `36/0` native `Q4_0`, `142/0` synthetic mGPU), `216/0` Rust tests, `4/4` Stage 4 GPU A/B/A **parity-neutral / non-regressing** (`tok_eq=True`, `sw_d=0.0 MiB`, `ΔVRAM=0.0 MiB`; hardware S1→S4 deltas isolated separately, `>60W` bursts `0.543–0.771s` in B.0, continuous `>=1.0s` `NOT_TESTED`), `D-11` Exp A/B `3/3 PASS`, Exp C `1/3 FAIL` (thermal `96°C`, `sw_d=0.0`), Exp D `#1/#2/#3/#4/#6 PASS` / `#5/#7 NOT_TESTED` / `#8 HARDWARE_BLOCKED`. Note: physical multi-GPU, `>=48 GB` RAM `Qwen4 pp>2048`, Windows post-`beta.2`, physical macOS/Metal, and ROCm/Vulkan remain **`NOT_TESTED` / `HARDWARE_BLOCKED`** — community hardware reports welcome in `#42`, `#69`, `#71`, `#96`!

---

## 3. Platform-Specific Announcement Drafts (#27)

### Hugging Face Model/Community Post
- **Angle:** Developer-focused note on running GGUF models with strict `dtype` separation (`F16` KV default; `Q4_0` KV flagged `EXPERIMENTAL` due to measured `PPL 774.173` collapse on `qwen2.5-q4_k_m`), `52/52` exact tokenizer parity across 9 local models (incl. `gemma-3-270m` SPM and `gemma-4`), zero-`libllama` runtime, and honest `VERIFIED_REAL_MODEL` vs `VERIFIED_SYNTHETIC` labeling (link `docs/measurements/z10b-validation/b6-integrated-final-report.md`).

### Hacker News (`Show HN` / Update Comment)
- **Title:** `Zwaan Inference: Native zero-libllama GGUF engine in Rust/C++/CUDA (Apache-2.0)`
- **Draft copy:** Lead with engineering tradeoffs, not hype: why 4 GB VRAM laptops expose allocator/PCIe/thermal walls; why we reject silent `Q4_0` KV defaults and legacy dynamic LRU (`-73.9s` modeled loss on `gemma26`); why we keep `pr33386` documented as interim until our native `ZwaanBlockQ4_0x8` clears real-model Exp C; how we caught our own Dynamic Boost `60->80->90 W` environment drift mid-benchmark and invalidated transitional runs; and our `nootxlm`-credited sequence-aware safety caveat. Link repo + `docs/measurements/z10b-validation/b6-integrated-final-report.md` (`4/4` Stage 4 parity-neutral A/B/A, Exp A/B `3/3 PASS`, Exp C `1/3` thermal abort `96°C`).

### Reddit (`r/LocalLLaMA` / `r/rust`)
- **Angle:** Transparent benchmark + systems design post: single-GPU `RTX 3050 Ti` 4 GB verified numbers separated strictly from synthetic multi-GPU tests, exact `47/47` C99 ABI, zero Python runtime deps, `D-11` sequence-level safety (no OS cache drops/swap hacks/`sysctl` mutations), and explicit invitation for community `SM75/80/89`, Windows, and Apple Silicon verification (`tools/validation/z9_external_hw_kit.py`). Link `b6-integrated-final-report.md` (`#39` `2K–32K` cold `OK`, `64K NOT_TESTED`).

### DEV.to / Engineering Blog Post
- **Outline:** (1) Why "sampled telemetry != continuously enforced floor" (`nootxlm` credit); (2) Isolating a 4-stage laptop power/Dynamic Boost transition without faking software gains; (3) Profiling scalar `std::lrintf` `Q8_0` quant (64% of kernel time -> `9.6×` speedup with AVX-512F/AVX2!); (4) `O(B²·bs) -> O(B·bs)` chained prefix attach (`attach_1024 = 0.009 ms`); (5) Honest `NOT_TESTED` & `INTERIM_RETAINED` scorecard (`b6-integrated-final-report.md`).

### LinkedIn Post
- **Angle:** *Free Engine, Paid Expertise* Apache-2.0 open-source engineering update — disciplined supply-chain hygiene (`NOTICE`, `REUSE.toml`, deterministic CycloneDX/SPDX SBOM, `deny.toml`), reproducible hardware-isolated benchmarking, and honest status reporting over vanity numbers (`b6-integrated-final-report.md`).

---

## 4. Proposed `v0.1.0` Stable Release Announcement Draft *(DO NOT POST — NOT APPROVED OR PUBLISHED)*

> **Gate:** `v0.1.0` is **NOT** tagged, approved, or published. Replace `[PENDING: ...]` placeholders only after final Z10-F integration, independent `verifier` GO verdict, Colab SM75 C2–C5 completion, and explicit maintainer sign-off.

**Title:** `Zwaan Inference v0.1.0 (Draft) — Hardware-Adaptive Native GGUF Engine, Zero libllama, Maintenance-First`

**Core message (all channels — GitHub Release / Discussions / HF / HN / Reddit / DEV / LinkedIn):**
- **What ships:** Independent zero-`libllama` native GGUF engine (`47/47` frozen C99 ABI v1, `ZERO_LIBGOMP`, zero Python runtime deps, `Apache-2.0` core), Rust control plane (`zwaan`/`zwaand`), `D-11` sequence-aware admission & resource safety (`zwaan.d11_boundary.v1`), `52/52` exact tokenizers across verified local families, and reproducible supply-chain provenance (`NOTICE`, `REUSE.toml`, deterministic CycloneDX 1.5 / SPDX 2.3 SBOM, `verify_provenance.py`).
- **Verified Z10-Final snapshot (`a8ac61c`; replace only with release SHA-256 / F10 verdict post-approval):**
  - Canonical compatibility registry (`159` entries, `33` primitives, `44` `ggml_type` enums): **`34` `VERIFIED_REAL_MODEL`** (`cpu_x86_64=35/64/9/51`, `cuda_sm75=33`, `cuda_sm86=7` unchanged), **`64` `VERIFIED_SYNTHETIC`**, **`10` `PARTIAL`** (incl. `plamo2` [GPU non-finite + CPU `[0]*16`], `bitnet` CPU-only), **`51` `UNSUPPORTED`** (fail-closed; `61/61` grouped in `z10f-unsupported-partial-grouping.md`).
  - Independent Colab Tesla T4 (`SM75`, `is_rtx_3050_ti: false`, `3.70 CU` cumulative F1, `session_terminated: true`, `0` active): **34-checkpoint matrix** **`33/34 OK`** (`31/32` archs GPU+CPU, `18` bit-exact, `15` diff), `1/34 CPU_ONLY_OK` (`plamo2`), `0/34` crashes; `olmoe_q40` step-1 near-tie (`+0.0301`), `gpt2` Wave B pure-GGML GELU probe (`9.665489e-04`, `cpu_vs_tanh=9.666445e-04`, `cuda_vs_tanh=5.045401e-06`); prior `7b1bb91` rerun `16/16` C++ suites, `C0–C4 PASS`, **`C5 PARTIAL`** (`5/6 PASS`, `1/6 REJECT` `d04_vs_base` `exact=False`). Post-SM75 `RopeMode::Neox` fix (`44bf69d`, synthetic `429/0`; real re-check recommended for `falcon-h1`/`lfm2`).
  - `D-04` `ggml-cpu-q40-repack-pr33386.patch`: **`INTERIM_RETAINED`** (`REMOVAL_CANDIDATE` across **both MoE and dense CPU** after `Q4_0x8` `48.64`/`55.04 dec`, dense `493.87` vs `323.28 GF` `1.53×` / `unmod` `328.37` vs `196.81 GF` `1.67×`, real dense CPU bit-exact, and `Q4_Kx8` `104.89/42.14` & `108.18/42.43` / unmod `107.40/42.18` & `107.37/41.79` bit-exact `77e4d280e5e8412f`; see `z10f-pr33386-removal-plan.md`).
  - Hygiene & reconciliation: clean unmodified GGML `1579b02` ASan/LSan/UBSan **`3/3`** (`native_loader fds=6`, `paged_kv 302/0`, `expert_cache enq=267 done=267 fail=0 parity=0.00e+00 max_eval_ns=999`), `pytest` `262 passed, 24 skipped` (`0` leaked files), `#32` `SmolLM2-135M` KV sparsity (`0.000%` zero, `0.992×` NO-GO, `Q8_0` `1.882×`, `Q4_0` `3.556×`), `test_zwaan_z8_arch_expansion` `55/0`, Rust `// SAFETY:` (`114`+`9`) + `#![deny(clippy::undocumented_unsafe_blocks)]`, Docker CPU smoke, `reuse 1129/1129` (`c27d79f`), `cargo-audit EXIT=0`, `twine`/`auditwheel` PASS, `0` code/doc files `>=1000L` (`40` raw meas JSONs, `2` archive files), `35` open issues reconciled (`0/9/4/22`, all `22 UNRESOLVED` individually reconciled, `#32/#60/#61/#39` AC-by-AC closure candidates; `61` deterministic Project #2 edits, `0` open->`Done`, `0` remote mutations).
  - Release-time placeholders: `[PENDING: final release SHA-256 checksums & F10 verifier verdict]`.
- **Honest scope disclosure:** State verified stable envelope (`Linux x86_64 CPU + tested NVIDIA SM86 [cooling-suspended] + independent SM75 [C0–C4 PASS / C5 PARTIAL / 33/34 OK]`, `F16` KV default) strictly separately from `VERIFIED_SYNTHETIC`, `PARTIAL` (`qwen4exp` `pp>2048`, `plamo2`), `EXPERIMENTAL` (`Q4_0` KV, `ZWAAN_CPU_REPACK`, `ZWAAN_PLE_CONT`, `meta_controller_enabled`), owner-selectable `D-ABI-1..3`/`D-SUB-4` (`Pre-v0.1.0` / `v0.2.0 additive minor` / `Deferred`), and `HARDWARE_BLOCKED`/`NOT_TESTED` (physical multi-GPU, physical Apple Silicon Metal, AMD ROCm, Vulkan discrete, Windows post-`beta.2`, `>=48 GB` RAM hosts).
- **Z-Reset note:** After `v0.1.0` stabilizes and ships, Zwaan enters a **maintenance-first** lifecycle (bug fixes, security patches, correctness/safety, OS/driver/dependency compatibility) — see `SUPPORT.md` and `docs/releases/v0.1.0-draft.md`.
