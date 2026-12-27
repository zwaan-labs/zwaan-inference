# Z10-Final Canonical Issue-to-Evidence Matrix

- **Evaluated tree:** `sprint/z10f-inventory` @ `e5c3b3f97e4716f85dccf45314a1054b13dc6be1` (`origin/main` baseline `b9894d9c72d5bb536492a3b91015d87205f4bf1c`; `27` commits ahead)
- **Live GitHub query:** `gh issue list --state open --limit 200` -> **`35` open issues** (`0` unlabeled, `0` unmilestoned); `gh pr list --state open --limit 50` -> **`0` open PRs** (`status: OK`, read-only)
- **Companion machine-readable matrix:** [`z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json)
- **Companion repo debt audit:** [`z10f-repo-debt-audit.md`](z10f-repo-debt-audit.md)
- **Closure policy:** Zero issues recommended for closure solely to lower the open count; every `VERIFIED_RESOLVED` requires 100% empirically verified acceptance criteria on `e5c3b3f`.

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
| `Z10B-20` (code hard-ceiling splits) | `04ccf3a`, `3830179`: `engine/mod.rs`, `main.rs`, `config.rs`, `bench.rs`, `candidates_tests.rs`, `lifecycle_seq.cpp`, `test_zwaan_z4_hybrid.cpp`, `test_zwaan_z43_moe_qsa.cpp`, `zwaan/native.py` all `<1000L` | `PARTIAL` (only `2` test files remain `>=1000L`) |
| `Z10B-29` (telemetry zeros & Python 47/47 ABI) | `zwaan_native_abi_exec.cpp:381-402` live `kv_mirror_cells`/`p3_ready`; `zwaan/_native_loader.py` binds `47/47` | `FIXED` (doc comment `engine/types.rs:7` still says `libargus_native_engine.so`) |
| `Z10B-40` (`D-04` native `Q4_0x8` graph wiring) | `ec940cf`: wired into `zwaan_arch_ops.cpp`, `zwaan_moe_split_graphs.cpp`, `zwaan_moe_split_hybrid_graphs.cpp`, `zwaan_moe_split_prefill.cpp`, `zwaan_weight_loader.cpp`, `zwaan_repack_loader.cpp` | `PARTIAL` (real-model Colab C3/Exp C & `Q4_K`/`Q2_K` pending; `pr33386` stays `INTERIM_RETAINED`) |
| `#18` Risk 1 (per-owner concurrency) | `ec940cf`: `.github/workflows/pr-policy.yml:32` | `PARTIAL` (Risk 2 live check + Risk 3 maintainer App/setting remain) |
| `#60` (policy doc, `AGENTS.md`, weekly workflow) | PR `#113` + `ec940cf`: `.github/workflows/compatibility-discovery.yml`, `AGENTS.md:77` | `PARTIAL` (`compatibility_discovery.py` scope/dedup gaps remain) |
| `#69` L1/L3/L5/L8/CUDA-13 diags | `telemetry/gpu.rs:438-439`, `release-windows.yml:139-140`, `v240_cross_vendor.rs:87-121`, `88e3978`/`04ccf3a` | `PARTIAL` (`hw_discovery/mod.rs:712` `desktop_session`, L2, L6 MSVC `expf` remain) |

---

## 3. Complete 35-Issue Evidence Matrix

| # | Milestone / Pri | Status (Sec. Gate) | Owner | Evidence at `e5c3b3f` | Remaining Acceptance Criteria |
| ---: | --- | --- | --- | --- | --- |
| `18` | CI/Pkg (`p2`) | `UNRESOLVED` (`APPROVAL`) | `consolidator` | `ec940cf` `pr-policy.yml:32` per-owner concurrency; `pr_policy_check.py:331` PATCH->POST fallback | Verify Risk 2 cross-suite stale check-run UX; Risk 3 (`app_id: 15368` spoofing) & `protect-main` require maintainer |
| `26` | Z8 (`p1`) | `UNRESOLVED` (`HW`) | `arch-dense` | PR `#113`: 9 local real models; 12 synthetic; Gemma-4-26B Stage 4 thermal-paused | Missing dense/MoE/hybrid primitives (`arch-dense`/`arch-hybrid`), real GGUF parity, Colab SM75 validation |
| `27` | Z8 (`p1`) | `UNRESOLVED` (`HW`) | `arch-hybrid` | `3830179` test hook guarded; `qwen35` real, `qwen4exp` partial `pp=64`; `mamba*`/`rwkv*`/`jamba`/`falcon-h1`/`nemotron-h` unsupported | SSM/Mamba/Mamba2/RWKV6/RWKV7/hybrid-conv + `RecurrentStateStore` rollback; `migrate_all_tier`; real `Qwen3-Next`/Mamba/RWKV |
| `28` | ExtHW (`p1`) | `HARDWARE_BLOCKED` | `external-hw` | `n_cpu_moe`/`P3` wired (`olmoe` SM86 real); `ec940cf` wired `Q4_0x8` into split prefill | Primary gate: `Qwen4-35B-A3B` `pp=2080 > 2048` on `>=48 GB` RAM host. Secondary: `Z10B-33`, `D-04` C3, `Z10B-30` |
| `29` | Z10-A (`p1`) | `UNRESOLVED` (`HW`) | `native-exec` | MT DDR + PCIe probes; `Z10B-05` synced; `D-11` Exp A/B `3/3 PASS`, Exp C `1/3` thermal abort | Colab C3 Exp A–D + post-maintenance local Stage 4; `Z10B-07` Optimus `gpus.first()` & `Z10B-17` `native_plan` audit |
| `30` | Z9 (`p2`) | `UNRESOLVED` (`APPROVAL`) | `native-exec` | `47bac5d` `P4` chained prefix; PR `#112` `zwaan_mgpu_*`; `Z10B-29` telemetry live | `Z10B-11` lock/rollback audit & `Z10B-15` paged delta `KQ_mask`; `RFC-Z9-ABI-01`, `Z10B-27`, `Z10B-48` approval-gated |
| `31` | Z9 (`p2`) | `APPROVAL_BLOCKED` | `maintainer` | Issue `status: blocked` on `#26`/`#27`; `[ABI-APPROVAL-NEEDED #3]`; unimplemented | Wait for `#26`/`#27` state stability + maintainer approval to freeze persistent manifest format |
| `32` | Z8 (`p3`) | `UNRESOLVED` | `native-exec` | Research RFC only; zero codec code in `engine/` | Prototype/measure lossless packing vs explicit lossy KV quant (`Q4_0` stays off-default experimental) |
| `33` | Z10-A (`p2`) | `UNRESOLVED` (`APPROVAL`,`HW`) | `native-exec` | `SIGILL` ISA probe; `Z10B-04` barrier/affinity/poll; `2e51cb1`/`2e5efb5` Q4_0x8 SIMD | `Z10B-44` PGO/LTO A/B (suspended/gated), `Z10B-43` upstream barrier PR (gated), Win `>64` CPU affinity (HW) |
| `34` | Z10-A (`p2`) | `UNRESOLVED` (`APPROVAL`) | `native-exec` | `45bc869` `zwaan_kernel_dispatch`/`zwaan_autotune` (`69/0`); SM86 Graphs ON `168–169 t/s` | Multi-shape continuous-batching error-910 check, warmup pre-touch, `Z10B-34` CF-03, `Z10B-49` (gated) |
| `35` | Z10-A (`p3`) | `APPROVAL_BLOCKED` (`HW`) | `maintainer` | Pure-GGML repro confirms `1.330e-03` drift on SM75/SM86 (inherited `1579b02`/`de66854`) | Maintainer approval for upstream `ggml-org/llama.cpp` PR; optional L4/A100 profiling |
| `36` | Z10-A (`p3`) | `APPROVAL_BLOCKED` | `maintainer` | Pure-GGML repro confirms `18,540` `initcheck` errors (`nonfinite=0`); naive memset rejected | Maintainer approval for upstream zero-extra-launch fix + MoE `ids` verification |
| `37` | Z8 (`p3`) | `UNRESOLVED` | `arch-hybrid` | `52/52` tok; `Q4_0` KV `PPL 774.173` (OFF default); LM-head requant `REJECTED` | `bitnet` / `TQ1_0`/`TQ2_0` substrate check/wiring (`arch-hybrid`); `Z10B-35` asym KV; `0.5B` `Q4_0` KV research |
| `38` | Z10-A (`p1`) | `UNRESOLVED` (`HW`) | `colab-val` | `5fa9189`/`ec940cf`/`e5c3b3f` harness + watchdog fixes (`9` tests); Exp A/B `3/3`, C `1/3` thermal | Colab C3 SM75 D-11 Exp A–D; post-maintenance 6-session `Z,R,Z,R,Z,R` + `nootxlm` second-reader run |
| `39` | Z10-A (`p2`) | `UNRESOLVED` (`HW`) | `colab-val` | `state_reuse_and_benny_suite.py`; `2K–32K` cold GPU OK; `BENNY-9.3` SHA-256 disjoint | Colab C4 `64K` cell + reuse sweeps; live `BENNY-9.3` MoE-CPU (paused `95C`); hybrid arms (`#27`) |
| `41` | CI/Pkg (`p2`) | `UNRESOLVED` (`APPROVAL`) | `consolidator` | `build_native_wheel.py` `--max-mib 99`; no PEP 503 index tool | Stage PEP 503 `--find-links` index (GH Release publish gated); audit `GGML_CPU_ALL_VARIANTS=ON` SSE4.2 |
| `42` | ExtHW (`p2`) | `HARDWARE_BLOCKED` | `external-hw` | `z9_external_hw_kit.py` (`958L`); Linux CPU+SM86 verified; Colab T4 C0/C1 PASS | Physical L4/A100/Blackwell, ROCm/HIP, `aarch64`, Windows SM75/80/89 & non-Qwen2, Mac |
| `43` | Z8 (`p2`) | `APPROVAL_BLOCKED` | `consolidator` | `g5-legacy-retirement-audit.md`: `BLOCKED / NOT_READY_FOR_DELETION`; `ci.yml`/`nightly.yml` apply `argus.patch` | Phase A safe `ARGUS_*` migration (`consolidator`); deletion gated on `#26/#27/#28`, independent oracles, maintainer approval |
| `44` | Z9 (`p3`) | `UNRESOLVED` (`HW`) | `native-exec` | PR `#112` synthetic `zwaan_mgpu_*` / `distributed` (`15/15`); `adaptive_mtp` fail-closed | Audit Z9 C++/Rust correctness; research structured outputs, MTP/draft, real multi-GPU/multi-node (HW) |
| `45` | Z7.7 (`p2`) | `UNRESOLVED` (`APPROVAL`) | `native-exec` | `04ccf3a` `api_models.rs:239`, auth/supervisor/inprocess_http fixes; Z7 `75s` soak | `Z10B-31` OpenAI in-process parity, `Z10B-19` scheduler audit, Exp D `#5/#7`, MoE HTTP E2E; `Z10B-27` gated |
| `49` | CI/Pkg (`p3`) | `UNRESOLVED` | `consolidator` | No CUDA cold-rebuild matrix sharding or `ccache`/`sccache` in workflows | Design/implement 4-runner CUDA `.cu` sharding + optional `ccache`/`sccache` |
| `50` | CI/Pkg (`p3`) | `APPROVAL_BLOCKED` | `consolidator` | `publish-pypi.yml` still `dnf install`s CUDA 12.8 RPMs; `Dockerfile.cuda` is `12.6.3` | Draft GHCR `manylinux_2_28+cuda-12.8` Dockerfile; publishing image + `@sha256` pin maintainer-gated |
| `51` | Z8 (`p2`) | `UNRESOLVED` (`HW`) | `arch-dense` | `zwaan_arch_mla.cpp` `deepseek2` MLA `VERIFIED_SYNTHETIC` (`memcheck` 0 err) | `PagedKvCache` latent slab, `deepseek32`/`kimi-*`/`glm-dsa`/`glm5-next`/`mistral-large4`, real GGUF parity |
| `52` | Z8 (`p1`) | `UNRESOLVED` | `native-exec` | PR `#113` `prune_shared` (`gemma-4-E4B` verified); `runner.cpp:265` still passes `flash_attn=true` | Fix `Z10B-09` `zwaan_qwen2_runner.cpp:265` vs `create.cpp`; hetero `PagedKvCache` MoE/mixed-KV completion |
| `53` | Z8 (`p2`) | `UNRESOLVED` (`HW`) | `arch-dense` | Synthetic `phi3`/`phimoe`, `mistral3`, `openai-moe` (non-MXFP4) | `MXFP4` `mul_mat_id` probe, `llama4` iRoPE/chunked/L2 QK-norm, parallel attn+FFN, `temp_scale`, `inkling2`, sparse idx |
| `54` | Z8 (`p1`) | `UNRESOLVED` (`HW`) | `arch-dense` | `Z10B-10` fixed; `52/52` tok on 9 local models incl. `gemma3` SPM & `gemma4` | `Z10B-55` (`qwen2.5`/`SmolLM2`/`olmoe` template nits), new family templates, real checkpoints for synthetic tokenizers |
| `55` | Z8 (`p2`) | `UNRESOLVED` (`HW`) | `arch-hybrid` | `qwen4exp` partial (`HC=4`, QSA, PLE); `qwen35moe`/`qwen3next` synthetic | Track released GGUFs in `compatibility-registry.json`; looped-block / hyper-conn primitives or escalation |
| `59` | Z8 (`p2`) | `UNRESOLVED` | `arch-inventory` | Recurring umbrella program (`#26–#30`, `#51–#55`, `#60`, `#61`) | Coordinate Z10-Final wave & sync roadmap docs (`docs-community`) |
| `60` | Z8 (`p2`) | `UNRESOLVED` | `consolidator` | Policy doc + `AGENTS.md:77` + `compatibility-discovery.yml` (`ec940cf`) landed | Extend `compatibility_discovery.py` beyond `llama.cpp`/`ggml.h` to SafeTensors/tokenizers/backends, `compatibility-registry.json`, `#28/#29/#30/#55` dedup |
| `61` | Z8 (`p2`) | `UNRESOLVED` (`HW`) | `colab-val` | `z8_eval_metrics.cpp`, `z8_model_matrix_harness.py`, `z8-validation-report/` (`6/6` SHA) | Colab T4 SM75 post-Z8 run (`C2–C5`), wire diff check to `compatibility-registry.json`, `>=48 GB` RAM host |
| `68` | Z8 (`p2`) | `APPROVAL_BLOCKED` | `maintainer` | `3/4` AC verified (PR `#110` `0ae29aa`); `config/mod.rs:56` still `"q4_0"` | Maintainer-approved breaking schema-v3 retirement alongside `#43` |
| `69` | Z7.7 (`p3`) | `UNRESOLVED` (`HW`) | `native-exec` | L1/L3/L5/L8/`Z10B-12` fixed; `hw_discovery/mod.rs:712` still Unix-only `WAYLAND_DISPLAY`/`DISPLAY` | Fix Windows `desktop_session` + L2 discovery polish; separate CUDA 13.5 eval & L6 MSVC `expf` on Win HW |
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
