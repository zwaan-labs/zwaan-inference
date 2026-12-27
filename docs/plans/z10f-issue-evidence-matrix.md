# Z10-Final Canonical Issue-to-Evidence Matrix

- **Evaluated tree:** `sprint/z10f-inventory` synced to `sprint/z10f-integrated` @ `600500b` (prior baseline `e5c3b3f97e4716f85dccf45314a1054b13dc6be1`; `origin/main` `b9894d9c72d5bb536492a3b91015d87205f4bf1c`)
- **Live GitHub query:** `gh issue list --state open --limit 200` -> **`35` open issues** (`0` unlabeled, `0` unmilestoned); `gh pr list --state open --limit 50` -> **`0` open PRs** (`status: OK`, read-only)
- **Companion machine-readable matrix:** [`z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json)
- **Companion repo debt audit:** [`z10f-repo-debt-audit.md`](z10f-repo-debt-audit.md)
- **Closure policy:** **Zero fabricated closures.** All `35` issues remain open until owner sign-off; Wave 2 closure candidates (`#60`, `#39`, `#61`) are listed in §5 strictly for maintainer review.
- **Hardware separation:** All Colab Tesla T4 (`SM75`) results (`7b1bb91`, `600500b`) are strictly independent (`is_rtx_3050_ti: false`); local RTX 3050 Ti cooling maintenance remains pending.

---

## 1. Status Summary (`35` Open Issues)

| Status | Count | Issues |
| --- | ---: | --- |
| `VERIFIED_RESOLVED` | **`0`** | — *(no open issue has 100% of its acceptance criteria closed at `e5c3b3f`)* |
| `DUPLICATE` | **`0`** | — *(`#67` was already closed as superseded in Z7.7)* |
| `OBSOLETE` | **`0`** | — *(`#59` is active recurring program; `#43`/`#31`/`#68` are blocked, not obsolete)* |
| `APPROVAL_BLOCKED` | **`6`** | `#31`, `#35`, `#36`, `#43`, `#50`, `#68` |
| `HARDWARE_BLOCKED` | **`4`** | `#28`, `#42`, `#71`, `#72` |
| `UNRESOLVED` | **`25`** | `#18`, `#26`, `#27`, `#29`, `#30`, `#32`, `#33`, `#34`, `#37`, `#38`, `#39`, `#41`, `#44`, `#45`, `#49`, `#51`, `#52`, `#53`, `#54`, `#55`, `#59`, `#60`, `#61`, `#69`, `#96` |
| **Total** | **`35`** | Exact match against live `gh issue list` and `b0/reconciliation_58.json` |

---

## 2. Delta Reconciliation: `b9894d9c` (`Z10-B.0`) -> `e5c3b3f` (`Z10-Final` Base)

Prior `Z10-B.0` docs (`docs/research/z10b/b0-integrated-reaudit.md` and `scratch/z10b-results/b0/reconciliation_58.json`) reflect `b9894d9c`. Direct code inspection at `e5c3b3f` confirms the following `Z10B-*` and issue sub-items **already landed** and must NOT be re-implemented:

| ID / Issue Item | Evidence at `e5c3b3f` | Current State |
| --- | --- | --- |
| `Z10B-02` (`P4` chained prefix lookup) | `47bac5d`: `engine/src/zwaan_paged_kv_share.cpp:124,580` | `FIXED` (keep `#30` open for `Z10B-11/15/27/48`) |
| `Z10B-04` (`P1` affinity, barrier fences, flat poll) | `88e3978`, `ed63a6a`, `f46f11c` | `FIXED` (keep `#33` open for `Z10B-43/44` & Win >64 CPU) |
| `Z10B-05` (PSI/reserve threshold sync) | `04ccf3a`, `3830179`: `controller.rs:30,170-173` <-> `zwaan_admission.h:35` | `FIXED` |
| `Z10B-05b` (`D-11` boundary contract) | `ac48c1e`, `61c1824`: `zwaan.d11_boundary.v1`, Exp A/B `3/3 PASS` | `PARTIAL` (Exp C thermal abort, Exp D `#5/#7 NOT_TESTED`, Colab C3 pending) |
| `Z10B-06` (double NVML poll) | `rust/crates/zwaan-core/src/telemetry/gpu.rs:432` reuses `nvml_map` | `FIXED` |
| `Z10B-08` (`corrupt_seq_byte_for_test` guard) | `3830179`: `#ifdef ZWAAN_ENABLE_TEST_HOOKS` (`zwaan_recurrent_state.h:228`, `checkpoint.cpp:443`) | `PARTIAL` (test hook guarded; `#27` arch/migration work open) |
| `Z10B-10` (silent ChatML fallback) | Z8 PR `#113`: `engine/src/zwaan_chat_template.cpp:288-291` | `FIXED` (`Z10B-55` parity nits remain under `#54`) |
| `Z10B-13` (`num_ctx < 4096` HTTP reject) | `04ccf3a`: `rust/crates/zwaand/src/api_models.rs:239-244` | `FIXED` (other `#45` items remain open) |
| `Z10B-20` (code hard-ceiling splits) | `04ccf3a`, `3830179`, `0e3a4e3`: `v240_cross_vendor.rs` & `z3_scheduler_suite.rs` split | **`FIXED` (`0` files `>=1000L`)** |
| `Z10B-29` (telemetry zeros & Python 47/47 ABI) | `zwaan_native_abi_exec.cpp:381-402`, `zwaan/_native_loader.py` `47/47`, `0e3a4e3` fixed `engine/types.rs:7` | `FIXED` |
| `Z10B-40` (`D-04` native `Q4_0x8` graph wiring) | `ec940cf`, `0e3a4e3` hardened, `7b1bb91`/`600500b` SM75 C3 `48` tensors (`native=70.77 > ggml=41.23`), C5 `d04_vs_base` `exact=False` | `PARTIAL` (`pr33386` stays `INTERIM_RETAINED` for `Q4_K` & tok-1 diff) |
| `#18` Risk 1 (per-owner concurrency) | `ec940cf`: `.github/workflows/pr-policy.yml:32` | `PARTIAL` (Risk 2 live check + Risk 3 maintainer App/setting remain) |
| `#60` (policy doc, `AGENTS.md`, weekly workflow, registry) | PR `#113`, `ec940cf`, `8b06ab8..f099e33`: canonical `compatibility-registry.json` + fail-loud discovery | `PARTIAL` (owner closure candidate — SafeTensors/tokenizer/backend discovery decision) |
| `#69` L1/L2-`SESSIONNAME`/L3/L5/L8/CUDA-13 diags | `telemetry/gpu.rs:438-439`, `hw_discovery/mod.rs:702-709`, `release-windows.yml:139-140`, `v240_cross_vendor/` | `PARTIAL` (Win CPU/GPU polish, CUDA 13.5 eval, L6 MSVC `expf` remain) |
| **Z10-Final Wave 1+2 (`600500b`)** | `consolidator` (`9e5c69e..90dd94a`), `arch-inventory` (`8b06ab8..f099e33`), `arch-dense` (`a1f804a..e5f3f81`), `native-exec` (`0e3a4e3`), `arch-hybrid` (`e1e6e70`, `51b5126`), `colab-val` (`7b1bb91`, `600500b`), `docs-community` (`3c76b81`, `a243202`) | `INTEGRATED` (Tesla T4 SM75 `16/16` C++ suites; `session_terminated: true`; `1.62 CU` total) |

---

## 3. Complete 35-Issue Evidence Matrix

| # | Milestone / Pri | Status (Sec. Gate) | Owner | Evidence at `e5c3b3f` | Remaining Acceptance Criteria |
| ---: | --- | --- | --- | --- | --- |
| `18` | CI/Pkg (`p2`) | `UNRESOLVED` (`APPROVAL`) | `consolidator` | `ec940cf` `pr-policy.yml:32` per-owner concurrency; `pr_policy_check.py:331` PATCH->POST fallback | Verify Risk 2 cross-suite stale check-run UX; Risk 3 (`app_id: 15368` spoofing) & `protect-main` require maintainer |
| `26` | Z8 (`p1`) | `UNRESOLVED` (`HW`) | `arch-dense` | `a1f804a..e5f3f81` (29 dense/35 cfg, 10 MoE, `llama4`, `deepseek2`, `mistral3` synth); `51b5126` (11 hybrid E2E); `600500b` SM75 `16/16` C++ / `4/4` C2 real | Real GGUF parity for new archs; `MXFP4`/`NVFP4` fail-closed; local RTX 3050 Ti Gemma-4-26B paused (cooling) |
| `27` | Z8 (`p1`) | `UNRESOLVED` (`HW`) | `arch-hybrid` | `e1e6e70`/`51b5126`: 11 SSM/ShortConv/hybrid/RWKV families E2E (`VERIFIED_SYNTHETIC`, SM75 `208/0`+`225/0`); `kimi-linear`/`rwkv6qwen2`/`bitnet`/encoders `PARTIAL` | Real GGUF validation (`Qwen3-Next`, Mamba, RWKV); wire `kimi-linear`/`rwkv6qwen2`; empirical reuse boundaries |
| `28` | ExtHW (`p1`) | `HARDWARE_BLOCKED` | `external-hw` | `n_cpu_moe`/`P3` wired (`olmoe` SM86 real); `ec940cf`/`0e3a4e3` `Q4_0x8` hardened | Primary gate: `Qwen4-35B-A3B` `pp=2080 > 2048` on `>=48 GB` RAM host. Secondary: `Z10B-33`, `Q4_K` D-04, `Z10B-30` |
| `29` | Z10-A (`p1`) | `UNRESOLVED` (`HW`) | `native-exec` | `0e3a4e3` D-04/D-11/serving (`35/0`, ASan clean); `7b1bb91`/`600500b` SM75 C3 D-11 Exp A–D PASS (`swap_d=0.0`) | Post-maintenance RTX 3050 Ti Exp C & Exp D `#5/#7`; C5 `d04_vs_base` tok-1 diff; `Z10B-07`/`Z10B-17`; `pr33386` `INTERIM_RETAINED` |
| `30` | Z9 (`p2`) | `UNRESOLVED` (`APPROVAL`) | `native-exec` | `47bac5d` `P4` chained prefix; PR `#112` `zwaan_mgpu_*`; `Z10B-29` telemetry live | `Z10B-11` lock/rollback audit & `Z10B-15` paged delta `KQ_mask`; `RFC-Z9-ABI-01`, `Z10B-27`, `Z10B-48` approval-gated |
| `31` | Z9 (`p2`) | `APPROVAL_BLOCKED` | `maintainer` | Issue `status: blocked` on `#26`/`#27`; `[ABI-APPROVAL-NEEDED #3]`; unimplemented | Wait for `#26`/`#27` state stability + maintainer approval to freeze persistent manifest format |
| `32` | Z8 (`p3`) | `UNRESOLVED` | `native-exec` | Research RFC only; zero codec code in `engine/` | Prototype/measure lossless packing vs explicit lossy KV quant (`Q4_0` stays off-default experimental) |
| `33` | Z10-A (`p2`) | `UNRESOLVED` (`APPROVAL`,`HW`) | `native-exec` | `SIGILL` ISA probe; `Z10B-04` barrier/affinity/poll; `2e51cb1`/`2e5efb5` Q4_0x8 SIMD | `Z10B-44` PGO/LTO A/B (suspended/gated), `Z10B-43` upstream barrier PR (gated), Win `>64` CPU affinity (HW) |
| `34` | Z10-A (`p2`) | `UNRESOLVED` (`APPROVAL`) | `native-exec` | `45bc869` `zwaan_kernel_dispatch`/`zwaan_autotune` (`69/0`); SM86 Graphs ON `168–169 t/s` | Multi-shape continuous-batching error-910 check, warmup pre-touch, `Z10B-34` CF-03, `Z10B-49` (gated) |
| `35` | Z10-A (`p3`) | `APPROVAL_BLOCKED` (`HW`) | `maintainer` | Pure-GGML repro confirms `1.330e-03` drift on SM75/SM86 (inherited `1579b02`/`de66854`) | Maintainer approval for upstream `ggml-org/llama.cpp` PR; optional L4/A100 profiling |
| `36` | Z10-A (`p3`) | `APPROVAL_BLOCKED` | `maintainer` | Pure-GGML repro confirms `18,540` `initcheck` errors (`nonfinite=0`); naive memset rejected | Maintainer approval for upstream zero-extra-launch fix + MoE `ids` verification |
| `37` | Z8 (`p3`) | `UNRESOLVED` | `arch-hybrid` | `52/52` tok; `Q4_0` KV `PPL 774.173` (OFF); `e1e6e70` `bitnet` CPU `TQ1_0`/`TQ2_0` synth (`40/0`, `PARTIAL` — CUDA/`I2_S` absent in `1579b02`) | Resolve BitNet CUDA/`I2_S` + runner dispatch; `Z10B-35` asym KV; `0.5B` `Q4_0` KV research |
| `38` | Z10-A (`p1`) | `UNRESOLVED` (`HW`) | `colab-val` | `7b1bb91`/`600500b` SM75 C3 D-11 Exp A–D PASS (`swap_d=0.0`), C5 `5/6 PASS` + `1/6 REJECT` (`exact=False`) | Post-maintenance RTX 3050 Ti Exp C & 6-session `Z,R,Z,R,Z,R`; `nootxlm` second-reader run |
| `39` | Z10-A (`p2`) | `UNRESOLVED` (`HW`) | `colab-val` | `7b1bb91` SM75 C4 `2K..64K` `qwen25_q40` `5/5 OK` + `BENNY-9.3` `15/15 OK` (`is_rtx_3050_ti: false`) | Post-maintenance RTX 3050 Ti `64K` & live `BENNY-9.3` MoE-CPU; hybrid arms (`#27`) |
| `41` | CI/Pkg (`p2`) | `UNRESOLVED` (`APPROVAL`) | `consolidator` | `build_native_wheel.py` `--max-mib 99`; no PEP 503 index tool | Stage PEP 503 `--find-links` index (GH Release publish gated); audit `GGML_CPU_ALL_VARIANTS=ON` SSE4.2 |
| `42` | ExtHW (`p2`) | `HARDWARE_BLOCKED` | `external-hw` | `z9_external_hw_kit.py` (`958L`); `7b1bb91`/`600500b` SM75 C0–C5 (`is_rtx_3050_ti: false`, `1.62 CU`, `session_terminated: true`) | Physical L4/A100/Blackwell, ROCm/HIP, `aarch64`, Windows SM75/80/89 & non-Qwen2, Mac; local RTX 3050 Ti cooling pending |
| `43` | Z8 (`p2`) | `APPROVAL_BLOCKED` | `consolidator` | `g5-legacy-retirement-audit.md`: `BLOCKED / NOT_READY_FOR_DELETION`; `90dd94a` fixed `repository.json` | Phase A `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT`; deletion gated on `#26/#27/#28`, independent oracles, maintainer approval |
| `44` | Z9 (`p3`) | `UNRESOLVED` (`HW`) | `native-exec` | PR `#112` synthetic `zwaan_mgpu_*`/`distributed`; `0e3a4e3` `MgpuTransferEngine` offset fallback | Research structured outputs, MTP/draft, real multi-GPU/multi-node (HW) |
| `45` | Z7.7 (`p2`) | `UNRESOLVED` (`APPROVAL`) | `native-exec` | `0e3a4e3` `#14` SSE `content+text`, `step.rs:525` cancel; `9e5c69e..90dd94a` `native.py` `import os`, Docker non-root/loopback; SM75 Exp D `7/7 OK` | `Z10B-31` OpenAI parity, `Z10B-19`, MoE HTTP E2E, long soak; `Z10B-27` gated |
| `49` | CI/Pkg (`p3`) | `UNRESOLVED` | `consolidator` | No CUDA cold-rebuild matrix sharding or `ccache`/`sccache` in workflows | Design/implement 4-runner CUDA `.cu` sharding + optional `ccache`/`sccache` |
| `50` | CI/Pkg (`p3`) | `APPROVAL_BLOCKED` | `consolidator` | `publish-pypi.yml` still `dnf install`s CUDA 12.8 RPMs; `Dockerfile.cuda` is `12.6.3` | Draft GHCR `manylinux_2_28+cuda-12.8` Dockerfile; publishing image + `@sha256` pin maintainer-gated |
| `51` | Z8 (`p2`) | `UNRESOLVED` (`HW`) | `arch-dense` | `a1f804a` `deepseek2` V3/R1/V3.1 & Kimi K2 enhancements (`SM75 C1 793/0`); stale `Z8.1` cleared | `PagedKvCache` latent slab, `deepseek32`/`kimi-*`/`glm-dsa`/`glm5-next`/`mistral-large4`, real GGUF parity |
| `52` | Z8 (`p1`) | `UNRESOLVED` | `native-exec` | PR `#113` `prune_shared`; `0e3a4e3` **`Z10B-09` CLOSED** (`zwaan_qwen2_runner.cpp:259` `req_fa_probe`) | Complete hetero `PagedKvCache` MoE/mixed-KV validation & additional architectures (`DeepSeek 4.1`) |
| `53` | Z8 (`p2`) | `UNRESOLVED` (`HW`) | `arch-dense` | `a1f804a..e5f3f81`: `llama4` iRoPE/chunked/L2 QK-norm, `mistral3 temp_scale`, parallel attn+FFN, ALiBi, sigmoid/grouped MoE (`49/49` synth) | `MXFP4`/`NVFP4`/`F8_E4M3` fail-closed (real `MXFP4` GGUF needed), `inkling2` rel-pos bias/SiTU, non-Qwen sparse idx |
| `54` | Z8 (`p1`) | `UNRESOLVED` (`HW`) | `arch-dense` | `a1f804a`: `Bloom`/`Gpt4o`/`falcon`/`bailingmoe*` pretoks + 6 templates (`323/0`); `olmo` newline passes | `kimi-k2` merge-free pretok; real checkpoints for synthetic-only tokenizers (`llama-bpe`/`deepseek-*`/`tekken*`/`glm4`/`t5`) |
| `55` | Z8 (`p2`) | `UNRESOLVED` (`HW`) | `arch-hybrid` | `qwen4exp` partial (`HC=4`, QSA, PLE); `qwen35moe`/`qwen3next` synthetic | Track released GGUFs in `compatibility-registry.json`; looped-block / hyper-conn primitives or escalation |
| `59` | Z8 (`p2`) | `UNRESOLVED` | `arch-inventory` | `8b06ab8..f099e33` canonical registry (`159` archs, `33` primitives, `44` `ggml_type`); recurring umbrella | Coordinate Z10-Final wave & sync roadmap docs (`docs-community`) |
| `60` | Z8 (`p2`) | `UNRESOLVED` | `consolidator` | Policy + `AGENTS.md:77` + workflow (`ec940cf`) + `compatibility-registry.json` fail-loud (`f099e33`, pytest `6/6`) | Owner closure candidate: decide on SafeTensors/Basalt/tokenizer/backend discovery extension |
| `61` | Z8 (`p2`) | `UNRESOLVED` (`HW`) | `colab-val` | `z8_eval_metrics.cpp`, `z8_model_matrix_harness.py`, `600500b` SM75 C0–C5 rerun (`16/16` C++ suites) | Align matrix diff with `compatibility-registry.json`; `>=48 GB` RAM `Qwen4-35B pp=2080` cell |
| `68` | Z8 (`p2`) | `APPROVAL_BLOCKED` | `maintainer` | `3/4` AC verified (PR `#110` `0ae29aa`); `config/mod.rs:56` still `"q4_0"` | Maintainer-approved breaking schema-v3 retirement alongside `#43` |
| `69` | Z7.7 (`p3`) | `UNRESOLVED` (`HW`) | `native-exec` | L1/L2-`SESSIONNAME` (`mod.rs:702-709`)/L3/L5/L8/`Z10B-12` all verified FIXED | Win CPU/GPU polish (`model_name`/cache/`device_id`), CUDA 13.5 eval, L6 MSVC `expf` on Win HW |
| `71` | ExtHW (`p2`) | `HARDWARE_BLOCKED` | `external-hw` | Hosted macOS CPU OK; paravirtual GPU fails closed on `GGML_PREC_F32` FA | Physical Apple Silicon / Intel Mac Metal runtime, UMA accounting, signing/notarization, Intel EOL |
| `72` | Z10-A (`p3`) | `HARDWARE_BLOCKED` | `external-hw` | `215de0e` static source audit complete (`z5-competitive-architecture-study.md`) | FerrousLLM `src/tiered.rs` is Windows-only Win32; requires Windows host for matched runtime benchmark |
| `96` | Z7.7 (`p2`) | `UNRESOLVED` (`HW`) | `native-exec` | PR `#99` planner, PR `#110` guards, PR `#113` `n_cpu_moe`/`P3`; `lifecycle.cpp:348,530` fail-closed | External `@Alias4D` Win `beta.5` check; `n_tensor_overrides`, `zwaand` MoE HTTP E2E, MoE `PagedKvCache` |

---

## 4. Actionable Owner Routing Summary (Z10-Final)

- **`native-exec`**: Primary `#29, #30, #32, #33, #34, #44, #45, #52, #69, #96`; secondary `#27, #28, #31` *(blocked)*, `#37`. Immediate code wins: `Z10B-09` (`zwaan_qwen2_runner.cpp:265`), `Z10B-11/15/19/31`, `hw_discovery/mod.rs:712` (`#69`), `D-04` `Q4_K`/`Q2_K` + `D-10`/`D-11` audit, `Z10B-33`/`Z10B-07`, `zwaan_mgpu_*` & `zwaand` review.
- **`arch-dense`**: Primary `#26, #51, #53, #54`; secondary `#52, #55`. Focus: Meta `llama4`, dense/attention/MoE/MLA primitives, `MXFP4` `mul_mat_id` probe, `Z10B-55` chat-template nits, `zwaan_arch_desc.cpp` stale `"in Z4.1b"`/`"in Z8.1"` diagnostics, SafeTensors expansion.
- **`arch-hybrid`**: Primary `#27, #37, #55`; secondary `#26, #51, #53`. Focus: `mamba`/`mamba2`, `rwkv6`/`rwkv7`, hybrid-conv/SSM (`jamba`, `falcon-h1`, `nemotron-h`, `granitehybrid`, `lfm2`, `kimi-linear`), `bitnet`/`TQ*` substrate audit, encoder/multimodal ABI escalation RFC.
- **`consolidator`**: Primary `#18, #41, #43, #49, #50, #60`; secondary `#68, #69`. Focus: `compatibility_discovery.py` `#60` completion, `pr_policy_check.py` Risk 2 review, `#41`/`#49`/`#50` CI/packaging specs, Phase A `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT` deprecation, `LICENSES/` + provenance hygiene.
- **`docs-community`**: Secondary `#59` (+ repo debt doc sync in [`z10f-repo-debt-audit.md`](z10f-repo-debt-audit.md) — fix remaining unowned `"zero GGML patches"` docs, stale `61c1824` baselines, and stale `ARGUS` doc/help strings).
- **`colab-val`** *(already active)*: Primary `#38` (C3 D-11 Exp A–D), `#39` (C4 `64K` + `BENNY-9.3`), `#61` (SM75 Z8+ matrix); secondary `#26, #27, #29, #42`.
- **`arch-inventory`** *(already active)*: Primary `#59`; secondary `#55, #60, #61` (`compatibility-registry.json`, `generate_compat_docs.py`).
- **`maintainer-gate`** *(no agent mutation)*: Primary `#31, #35, #36, #68` (+ `#43` approval gate); secondary `#18, #30, #33, #34, #41, #45, #50`.
- **`external-hardware`**: Primary `#28` (`>=48 GB` RAM), `#42`, `#71` (physical Mac), `#72` (Windows FerrousLLM); secondary `#33, #35, #38` (`nootxlm`), `#44, #51, #53, #54, #61, #69, #96` (`@Alias4D`).

---

## 5. Owner Closure Candidates (No Automatic Closures Performed)

Per policy, zero issues are closed automatically; the maintainer may choose to close or rescope these after reviewing the evidence above:
- **`#60` (strongest candidate):** Policy doc, `AGENTS.md:77` link, SHA-pinned weekly workflow (`ec940cf`), and canonical `compatibility-registry.json` fail-loud integration (`8b06ab8..f099e33`) are complete; decide whether SafeTensors/Basalt/tokenizer/backend discovery extensions belong in `#60` or a follow-up issue.
- **`#39` (conditional):** Colab Tesla T4 SM75 C4 verified `2K..64K` `qwen25_q40` (`5/5 OK`) and `BENNY-9.3` (`15/15 OK`); keep open until post-maintenance RTX 3050 Ti validation and `#27` hybrid arms run (or accept SM75 explicitly).
- **`#61` (conditional):** `z8_eval_metrics.cpp`, `z8_model_matrix_harness.py`, and Colab Tesla T4 SM75 C0–C5 rerun (`16/16` C++ suites, `600500b`) are complete; `>=48 GB` RAM `Qwen4-35B pp=2080` and registry diff automation remain open.
