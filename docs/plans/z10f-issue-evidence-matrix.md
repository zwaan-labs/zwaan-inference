# Z10-Final Canonical Issue-to-Evidence Matrix

- **Evaluated tree:** `sprint/z10f-inventory` synced to `sprint/z10f-integrated` @ `1dd2329faad906e330368e60b2b33b63e10a56e4` (`origin/main` `b9894d9c72d5bb536492a3b91015d87205f4bf1c`; prior `e5c3b3f`, `600500b`, `65af057`, `f953b45`)
- **Live GitHub query (Wave 1.2):** `35` open issues, `9` closed issues, `0` open PRs (`0` remote issues closed). **GitHub Project #2 applied & verified:** `PR #2` added (`PVTI_lADOFhLmYs4BwSTbzhVkNeg`, `Done`), `61/61` field edits applied (`0` mismatches, `0` unexpected diffs, `0` open issues marked `Done`).
- **Registry snapshot (`f953b45`):** `159` architectures — top-level **`34` `VERIFIED_REAL_MODEL` / `64` `VERIFIED_SYNTHETIC` / `10` `PARTIAL` / `51` `UNSUPPORTED`**; `cpu_x86_64 = 35/64/9/51` (`plamo2` downgraded to `cpu_x86_64: PARTIAL`, `cuda_sm75: PARTIAL`, `cuda_sm75=33`, `cuda_sm86=7`); `--diff-registry` RC=0 (`Matched: 19 | Promoted: 0 | Drifted: 0 | Missing: 0`).
- **Companion files:** [`z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json) · [`z10f-repo-debt-audit.md`](z10f-repo-debt-audit.md) · [`z10f-project2-reconciliation.md`](z10f-project2-reconciliation.md) · [`z10f-pr33386-removal-plan.md`](z10f-pr33386-removal-plan.md)
- **Hardware separation:** All Colab Tesla T4 (`SM75`) results (`7b1bb91`, `600500b`, `7003a00`, `07936c7`) are strictly independent (`is_rtx_3050_ti: false`; cumulative F1 delta **`3.7 CU`**; `session_terminated: true`). Local heavy GPU/CPU benchmarking remains suspended pending cooling maintenance.
- **Honesty invariant:** **Zero fabricated closures.** `9` issues are `APPROVAL_BLOCKED`, `4` are `HARDWARE_BLOCKED`, and `22` remain `UNRESOLVED` (all `22` individually decomposed in §4; owner closure candidates `#32, #60, #61, #39` detailed per-AC in §5).

---

## 1. Status Summary (`35` Open Issues at `1dd2329`)

| Status | Count | Issues |
| --- | ---: | --- |
| `VERIFIED_RESOLVED` | **`0`** | — *(zero auto-closures / zero fabricated closures)* |
| `DUPLICATE` | **`0`** | — *(`#67` was already closed in Z7.7)* |
| `OBSOLETE` | **`0`** | — *(`#59` is recurring active program)* |
| `APPROVAL_BLOCKED` | **`9`** | `#18`, `#31`, `#35`, `#36`, `#41`, `#43`, `#49`, `#50`, `#68` |
| `HARDWARE_BLOCKED` | **`4`** | `#28`, `#42`, `#71`, `#72` |
| `UNRESOLVED` | **`22`** | `#26`, `#27`, `#29`, `#30`, `#32`, `#33`, `#34`, `#37`, `#38`, `#39`, `#44`, `#45`, `#51`, `#52`, `#53`, `#54`, `#55`, `#59`, `#60`, `#61`, `#69`, `#96` |
| **Total** | **`35`** | Identical match to `z10f-issue-evidence-matrix.json` & live GitHub |

---

## 2. Key Integrated Evidence (`e5c3b3f -> f953b45`)

| Commit | Wave | Scope & Verified Evidence |
| --- | --- | --- |
| `1f01bf4`..`65af057` | Prior | CI/Docker/REUSE/packaging (`#18`, `#41`, `#49`, `#50`, `#60`), Wave 1–3 archs (`+24`, `7f0a552`, `f2bc25d`), `Q4_Kx8` SIMD (`5031112`/`0454c16`/`53677cf`), `--diff-registry` (`718613f`), synth KV codec (`eab2490`), SM75 `33/34 OK` (`7003a00`), `z8` test `55/0` (`65af057`) |
| `40b4d81` | A4 | `docs/architecture/z10f-unsupported-partial-grouping.md` (`133L`, all `61` `PARTIAL`/`UNSUPPORTED` archs) + parity test (`tests/test_compatibility_registry.py` `9/9`) |
| `9b03439` | A2 | `zwaan_qwen2_layer_major.cpp:415,425,462,473` scalar `arch.n_head` -> `nh_l = arch.head_at(il)`; `#32` real KV dump (`SmolLM2-135M`, `pass=5 fail=0`, `exact_zero_pct=0.000%`, RLE/BP/BPXOR `0.992x` -> `NO-GO`, `Q8_0` `1.882x`, `Q4_0` `3.556x`); `zwaan_dense_q40_bench.cpp` (`234L`); code audits for `#30/#34/#45/#69/#96` |
| `803dbf8` | A3 | `tests/test_validation_runner.py` 3-file leak fixed (`pytest 262 passed, 24 skipped, 4 subtests, 0 leaks`); clean unmodified GGML `1579b02` ASan/LSan/UBSan `3/3` RC=0 (`native_loader fds=6`, `paged_kv 302/0`, `expert_cache enq=267 done=267 fail=0`); `z10f-pr33386-removal-plan.md` (`83L` draft); `z10f-security-licensing-audit.md:26` (`1129/1129`) |
| `17301f1` | A1 | `GGML_PREC_F32` + defensive `ggml_cont` in `build_plamo2_graph`/`build_bitnet_kv_graph` (`hybrid_e2e 407/0`); `z10f-subsystem-abi-escalations.md` (`278L`) `D-ABI-1/2/3` & `D-SUB-4` proposal (`pangu-embedded` removed, `eagle3` sidecar-only) |
| `07936c7` | B | Colab SM75 (`is_rtx_3050_ti: false`, `0.34 CU`, `3.7 CU` cum.): `4096x4864 N=32` `ZwaanBlockQ4_0x8` **`493.87`** vs `pr33386` **`323.28 GF`** (`1.53x`; `unmod` `328.37` vs `196.81 GF`, `1.67x`); dense CPU `qwen2_q40`/`gemma3_q40`/`qwen35_q40` 100% bit-exact within noise (`pr33386` `REMOVAL_CANDIDATE` across BOTH MoE & dense); unmod MoE `olmoe_q40` `134.59/49.62` & `132.46/57.41`, `olmoe_q4km` `107.40/42.18` & `107.37/41.79` (`77e4d280e5e8412f`); `plamo2` still `CPU_ONLY_OK` (GPU non-finite, CPU `[0]*16` `sha16=90b44c0fdcab6576`); pure-GGML GELU probe `max_abs_cpu_vs_cuda=9.665489e-04` (`cpu_vs_tanh=9.666445e-04`, `cuda_vs_tanh=5.045401e-06`) |
| `44bf69d` | NeoX | Aligned `RopeMode` (`Neox` vs `Normal` vs `None`) with `llama.cpp-v240` across `falcon-h1`, `lfm2`, `lfm2moe`, `bitnet`, `plamo2` (`test_zwaan_hybrid_e2e 429/0`, `arch_hybrid_ssm 225/0`, `z4_hybrid 327/0`) |
| `f953b45` | C1 | Synced `compatibility-registry.json` (`159` archs, `cpu_x86_64=35/64/9/51`, `plamo2` downgraded to `cpu_x86_64: PARTIAL`, `--diff-registry` RC=0 `0` drift, `verify_provenance.py` `7/7`, `files_checked=1156, errors=0`) |

---

## 3. Complete 35-Issue Matrix at `1dd2329`

| # | Status (Sec.) | Primary Owner | Key Evidence / Remaining Blocker Summary |
| ---: | --- | --- | --- |
| `18` | `APPROVAL_BLOCKED` | `consolidator` | Risk 1 (`ec940cf`) + Risk 2 (`1f01bf4`) fixed; Risk 3 (`app_id: 15368`) & `protect-main` await maintainer |
| `26` | `UNRESOLVED` (`HW`) | `arch-dense` | `34` real / `64` synth; Wave B GELU probe (`9.665489e-04`), NeoX (`44bf69d`); `plamo2`, post-NeoX, `10/51`, RTX 3050 Ti remain (§4) |
| `27` | `UNRESOLVED` (`HW`) | `arch-hybrid` | `17301f1` + `44bf69d` (`429/0`); `plamo2` `[0]*16` + GPU non-finite, post-NeoX `falcon-h1`/`lfm2`, `Qwen3-Next`/`kimi-linear` (§4) |
| `28` | `HARDWARE_BLOCKED` | `external-hardware` | Code ready; primary gate: real `Qwen4-35B-A3B` `pp=2080 > 2048` on `>=48 GB` RAM host (local `31 GiB`) |
| `29` | `UNRESOLVED` (`HW`) | `native-exec` | Wave B dense+MoE `Q4_0`/`Q4_K` + `z10f-pr33386-removal-plan.md` done; local RTX 3050 Ti & owner `pr33386` approval (§4) |
| `30` | `UNRESOLVED` (`APPR`) | `native-exec` | `P4` + Z9 + Wave A2 `Z10B-11`/`15` audit clean + ASan `302/0`; `RFC-Z9-ABI-01`, `Z10B-27`, `Z10B-48` gated (§4) |
| `31` | `APPROVAL_BLOCKED` | `maintainer-gate` | `status: blocked` on `#26/#27` semantics + `[ABI-APPROVAL-NEEDED #3]` format freeze |
| `32` | `UNRESOLVED` | `native-exec` | **`READY_TO_CLOSE_ON_MAIN_MERGE` (§5):** synth `24/0` + real `SmolLM2-135M` KV `5/0` (`0.000%` zero, `0.992x` NO-GO lossless); optional Zstd/LZ4 (§4) |
| `33` | `UNRESOLVED` (`APPR`,`HW`) | `native-exec` | `Q4_Kx8` + `Q4_0x8` SIMD done; `Z10B-43`/`44` gated/suspended, Win `>64` CPU affinity HW (§4) |
| `34` | `UNRESOLVED` (`APPR`) | `native-exec` | Dispatch/autotuner + Wave A2 circuit breaker audit clean; error-910 check, `Z10B-34`, `Z10B-49` (§4) |
| `35` | `APPROVAL_BLOCKED` (`HW`) | `maintainer-gate` | Pure-GGML `fattn-mma-f16` `VKQ_C` repro done; upstream PR approval / optional L4/A100 profiling |
| `36` | `APPROVAL_BLOCKED` | `maintainer-gate` | Pure-GGML MMQ `src1_q8_1_padding` `initcheck` repro done; upstream PR approval |
| `37` | `UNRESOLVED` | `arch-hybrid` | CPU `bitnet` + `GGML_PREC_F32` + NeoX; BitNet CUDA/`I2_S` gap, `Z10B-35`, `0.5B` `Q4_0` KV (§4) |
| `38` | `UNRESOLVED` (`HW`) | `colab-val` | SM75 C3/C5/Wave B done; local RTX 3050 Ti Exp C & 6-session `Z,R,Z,R,Z,R`, `nootxlm` second-reader (§4) |
| `39` | `UNRESOLVED` (`HW`) | `colab-val` | **`KEEP_OPEN_MANDATORY_AC_REMAINING` (§5):** SM75 `2K..64K` + `BENNY-9.3` expert-cache done; 6 live KV-reuse workloads, `#27` hybrid arms, local `64K` missing (§4) |
| `41` | `APPROVAL_BLOCKED` | `consolidator` | `1f01bf4` `generate_pep503_index.py`; GH Releases PEP 503 publish & SSE4.2 audit (maintainer/CI) |
| `42` | `HARDWARE_BLOCKED` | `external-hardware` | SM75 done; L4/A100/Blackwell, ROCm/HIP, `aarch64`, Windows SM75/80/89 & non-Qwen2, Mac unavailable |
| `43` | `APPROVAL_BLOCKED` | `consolidator` | G5 `llama.cpp`/`ARGUS` deletion gated on `#26/#27/#28`, oracles, approval (`pr33386` plan separate at `803dbf8`) |
| `44` | `UNRESOLVED` (`HW`) | `native-exec` | Z9 synth `zwaan_mgpu_*` + `adaptive_mtp` fail-closed; structured outputs/MTP/multi-GPU RFC (§4) |
| `45` | `UNRESOLVED` (`APPR`) | `native-exec` | `Z10B-31` + `Z10B-19` clean + pytest `0`-leak + ASan `3/3` RC=0; soak & `Z10B-27` gated (§4) |
| `49` | `APPROVAL_BLOCKED` | `consolidator` | `1f01bf4` `cuda-sharded-build.yml` draft; live GH Actions cold run needs maintainer push/PR |
| `50` | `APPROVAL_BLOCKED` | `consolidator` | `fa5018e` `Dockerfile.manylinux-cuda128` draft; GHCR publish & `@sha256` pin (maintainer) |
| `51` | `UNRESOLVED` (`HW`) | `arch-dense` | `deepseek2`/Kimi K2 synth (`793/0`); `PagedKvCache` latent slab & new families / real GGUFs (§4) |
| `52` | `UNRESOLVED` | `native-exec` | `Z10B-09` + hetero MoE `PagedKvCache` (`77/0`) + `head_at(il)` + ASan `302/0`; real multi-arch (§4) |
| `53` | `UNRESOLVED` (`HW`) | `arch-dense` | Wave 1–2 primitives + `z8` `55/0`; `MXFP4` real GGUF, `inkling2`, non-Qwen sparse indexers (§4) |
| `54` | `UNRESOLVED` (`HW`) | `arch-dense` | `52/52` tok + `Z10B-10` + `kimi-k2` (`323/0`); real checkpoints for synth-only tokenizers (§4) |
| `55` | `UNRESOLVED` (`HW`) | `arch-hybrid` | `61`-arch grouping + `pangu-embedded`/`eagle3` alignment; looped/HC primitives & GGUFs (§4) |
| `59` | `UNRESOLVED` | `arch-inventory` | Recurring 2-sprint umbrella program tracking active wave issues (§4) |
| `60` | `UNRESOLVED` | `consolidator` | **`READY_TO_CLOSE_ON_MAIN_MERGE` (§5):** `6/6` core AC + guardrails done; optional online Basalt omitted (§4) |
| `61` | `UNRESOLVED` (`HW`) | `colab-val` | **`ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE` (§5):** all 5 original deliverables `MET`; high-RAM `Qwen4 pp=2080` literally `optional`, SM75 `MET` (§4) |
| `68` | `APPROVAL_BLOCKED` | `maintainer-gate` | `3/4` AC done; schema-v3 breaking retirement of `DEFAULT_KV_CACHE_TYPE="q4_0"` alongside `#43` |
| `69` | `UNRESOLVED` (`HW`) | `native-exec` | L1/SESSIONNAME/L3/L5/L8/`Z10B-12` + Wave A2 audit clean (`0` bare `expf`); Win L6 & CUDA 13.5 (§4) |
| `71` | `HARDWARE_BLOCKED` | `external-hardware` | Hosted `macos-15` CPU OK; physical Apple Silicon / Intel Mac Metal unavailable |
| `72` | `HARDWARE_BLOCKED` | `external-hardware` | Static study complete (`215de0e`); FerrousLLM `src/tiered.rs` is Windows-only Win32 |
| `96` | `UNRESOLVED` (`HW`) | `native-exec` | Planner/HTTP E2E + `n_tensor_overrides` fail-closed verified; `@Alias4D` Win `beta.5` & ABI (§4) |

---

## 4. Explicit 4-Bucket Breakdown for All `22` `UNRESOLVED` Issues

| # | `completed_ac` | `actionable_local_remaining` | `hw_external_blockers` | `owner_approval_blockers` |
| ---: | --- | --- | --- | --- |
| `26` | `98d13c5`/`61be727`/`7f0a552`/`f2bc25d`; `40b4d81` (`61` grouping); `17301f1` `GGML_PREC_F32`+doc align; `44bf69d` NeoX (`429/0`); `07936c7` GELU probe (`9.665489e-04` vs `tanhf` `5.045401e-06`); `f953b45` (`34/64/10/51`, `cpu=35/64/9/51`) | `plamo2` upstream `llama.cpp-v240` check (GPU non-finite + CPU `[0]*16` `sha16=90b44c0fdcab6576`); `gpt2` `llama-cli` parity | Post-NeoX `falcon-h1`/`lfm2`/`plamo2` real re-check; `10 PARTIAL`/`51 UNSUPPORTED` & `MXFP4`/`NVFP4` real GGUFs; RTX 3050 Ti Gemma-4-26B | `D-ABI-1/2/3` & `D-SUB-4` (`z10f-subsystem-abi-escalations.md`) |
| `27` | `61be727`/`7f0a552`; `17301f1` `plamo2`/`bitnet` `GGML_PREC_F32` (`407/0`); `44bf69d` NeoX (`429/0`, `225/0`, `327/0`); `3830179`+`803dbf8` ASan `302/0`; `f953b45` `plamo2 cpu=PARTIAL` | `plamo2` upstream `llama.cpp-v240` check (GPU non-finite + CPU `[0]*16` `90b44c0fdcab6576`) | Post-NeoX `falcon-h1`/`lfm2`/`plamo2` real re-check; `Qwen3-Next` (`>10 GB`), `kimi-linear`; empirical reuse sweeps | none (`[]`) |
| `29` | `eab2490` `Z10B-07`/`17`; `Q4_Kx8` SIMD (`77e4d280e5e8412f`); `9b03439` `zwaan_dense_q40_bench.cpp` (`234L`); `07936c7` Wave B (`493.87` vs `323.28 GF`, `1.53x`, dense CPU bit-exact, unmod MoE pass); `803dbf8` removal plan (`83L`) + ASan `3/3` | none (`[]`) | Post-maintenance local RTX 3050 Ti D-11 Exp C & Exp D `#5/#7`; C5 `olmoe_q40_moecpu_d04_vs_base` tok-1 diff | Owner sign-off to delete `pr33386` (`z10f-pr33386-removal-plan.md`) |
| `30` | `47bac5d` `P4`; PR `#112` `zwaan_mgpu_*`; `Z10B-29`; `9b03439` `Z10B-11` `mu_` guards (`compact:23`, `seq:384,393,398,408`, `share:334,340,788`) & `Z10B-15` `& 15u` (`eval:247,345,687`); `803dbf8` ASan `302/0` | none (`[]`) | none (`[]`) | `RFC-Z9-ABI-01`; `Z10B-27` (`[ABI-APPROVAL-NEEDED #2]`); `Z10B-48` indirect block-table FA |
| `32` | `eab2490` synth `16 MiB` (`24/0`, restore `us`); `9b03439` real `SmolLM2-135M` KV (`5/0`, `0.000%` zero, `0.992x` / `1.0076-1.0078` amp, `Q8_0` `1.882x` `cos=0.999970`, `Q4_0` `3.556x` `cos=0.992400`); `z10f-kv-packing-eval.md` (`52L`) | none (`[]`) | GPU H2D/D2H transfer reduction & end-to-end reuse economics not measured (thermal suspension) | `READY_TO_CLOSE_ON_MAIN_MERGE` (optional Zstd/LZ4 zero-new-deps cold host-spill deferred) |
| `33` | `Z10B-04` SIGILL ISA; `Q4_Kx8` SIMD + overflow guard; `07936c7` `Q4_0x8` `493.87 GF` + unmod `olmoe_q4km` `107.40/42.18` | none (`[]`) | Local CPU PGO/LTO A/B suspended; Win `>64` CPU `SetThreadGroupAffinity` | `Z10B-43` upstream barrier PR; `Z10B-44` PGO/LTO release gate |
| `34` | `45bc869` dispatch/autotuner (`69/0`); SM86 Graphs ON/OFF; `9b03439` `CudaGraphCircuitBreaker` (`zwaan_kernel_dispatch.cpp:231-257,329-334`) & `warmup_prefill` (`L292,343`) clean | none (`[]`) | Multi-shape continuous-batching error-910 & warmup/`token_embd` pre-touch check (post-maintenance) | `Z10B-34` CF-03 indirect MoE Graph; `Z10B-49` Basalt `cudaEventQuery` |
| `37` | `61be727` CPU `bitnet`; `17301f1` `GGML_PREC_F32` + `D-SUB-4(g)`; `44bf69d` NeoX (`429/0`); `eab2490`+`9b03439` `Q4_0` vs `Q8_0` vs lossless (`max_err=1.071`, off-default) | `Z10B-35` asymmetric `K=Q8_0/V=Q4_0/Q5` eval | BitNet CUDA/`I2_S` absent in `1579b02` & real BitNet GGUF; `0.5B` `Q4_0` KV PPL sweep | `D-SUB-4(g)` BitNet CUDA/`I2_S` scope decision |
| `38` | Harness/watchdog; `7b1bb91`/`600500b`/`7003a00`/`07936c7` SM75 C3 Exp A–D, C5 `5/6`, Wave B (`swap_d=0.0`) | none (`[]`) | Post-maintenance local RTX 3050 Ti Exp C & 6-session `Z,R,Z,R,Z,R`; `nootxlm` second-reader | none (`[]`) |
| `39` | `7b1bb91` SM75 C4 `qwen25_q40` `2K..64K` (`5/5 OK`) & `BENNY-9.3` expert-cache (`15/15 OK`); `state_reuse_and_benny_suite.py` (`433L`); `803dbf8` ASan `302/0` | `6` live KV/prefix-cache reuse workloads & compatible-hit / cold-vs-warm / H2D/D2H metrics (`MANDATORY_REMAINING`) | Local RTX 3050 Ti `64K` & live `BENNY-9.3` MoE-CPU; `#27` hybrid/recurrent arms | `KEEP_OPEN_MANDATORY_AC_REMAINING` |
| `44` | PR `#112` Z9 synth `zwaan_mgpu_*` + `distributed` (`15/15`); `adaptive_mtp` fail-closed (`zwaan_native_abi_lifecycle.cpp:530`) | none (`[]`) | Physical multi-GPU / multi-node serving unavailable | RFC approval for structured outputs / MTP / multi-node |
| `45` | `5031112` `Z10B-31` + `// SAFETY:`; `eab2490` HTTP E2E; `9b03439` `Z10B-19` (`policy.rs:375-382`) clean; `803dbf8` pytest `0`-leak + ASan `3/3` RC=0 | none (`[]`) | Long-duration serving soak on post-maintenance host | `Z10B-27` HTTP `isolation_domain` (`[ABI-APPROVAL-NEEDED #2]`) |
| `51` | `a1f804a`/`98d13c5` `deepseek2` & Kimi K2 MLA synth (`793/0`); `40b4d81` grouping | MLA latent KV slab in `PagedKvCache`/`StateCompatDescriptor` & non-ABI-breaking families (`deepseek32`, `glm-dsa`, `kimi-linear/k3/k31`, `mistral-large4`) | Real released GGUF parity vs `1579b02` | `D-SUB-4(a)` `kimi-*` / GLM / Mistral escalation |
| `52` | `0e3a4e3` `Z10B-09`; PR `#113` `prune_shared`; `eab2490` hetero MoE `PagedKvCache` (`77/0`); `9b03439` `head_at(il)`; `803dbf8` ASan `302/0` | none (`[]`) | Real multi-arch hetero validation (e.g. DeepSeek 4.1) & local GPU regression | none (`[]`) |
| `53` | `a1f804a`/`98d13c5` Wave 1–2 primitives (`+24`); `65af057` `z8` `55/0`; `MXFP4`/`NVFP4`/`F8_E4M3` fail-closed | `inkling2` rel-pos bias/SiTU & non-Qwen sparse indexers (non-ABI-breaking) | Real `MXFP4` GGUFs & parity vs `1579b02` | `D-SUB-4(d)` `inkling2*` scope decision |
| `54` | `Z10B-10` closed; `52/52` tok + `kimi-k2` pretok + `6` templates (`z8_tokenizer 323/0`) | none (`[]`) | Real released GGUFs for synth-only tokenizers (`llama-bpe`/`deepseek-*`/`tekken*`/`glm4`/`t5`/`kimi-k2`) | none (`[]`) |
| `55` | `40b4d81` `61`-arch grouping; `17301f1` `pangu-embedded`/`eagle3` alignment + `D-SUB-4` | Looped-block / hyper-connection primitives (non-ABI-breaking) | Released GGUFs for `inkling2*`, `deepseek4/4.1`, `glm5-next`, `kimi-k3/k31`, `minimax-m3`, `Qwen 3.8/Flash Next` | `D-SUB-4` decisions (`z10f-subsystem-abi-escalations.md`) |
| `59` | Z10-Final wave coordination, registry (`f953b45`), `61`-arch grouping (`40b4d81`), ABI proposal (`17301f1`) | none (`[]`) | Tracks downstream HW-gated wave issues (`#26–#29`, `#51–#55`, `#61`) | Recurring 2-sprint program — never auto-closed |
| `60` | PR `#113` policy; `AGENTS.md:77` + SHA-pinned weekly workflow; `f099e33` + `1f01bf4` `audit_registry_coverage`; tests PASS | none (`[]`) | none (`[]`) | `READY_TO_CLOSE_ON_MAIN_MERGE` (optional online Basalt feed omitted) |
| `61` | `718613f` `--diff-registry` (`f953b45` `0` drift); `7003a00` SM75 `34`-ckpt + `16/16` suites; `07936c7` Wave B; `z8_eval_metrics.cpp` matched oracle; `plamo2 cpu=PARTIAL` | none (`[]`) | Optional `>=48 GB` RAM `Qwen4 pp=2080`; ongoing Wave 2/3 per-ckpt `1579b02` oracle (`#26`/`#51–#55`) | `ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE` |
| `69` | L1/SESSIONNAME/L3/L5/L8/`Z10B-12` (`600500b`); `9b03439` `windows_cpu.rs` & `gpu.rs:580-615` clean (`0` bare `expf` in `engine/src/`) | none (`[]`) | Physical Windows L6 MSVC `/arch:AVX2` scalar CRT `expf` trace (`Z10B-47`) | Separate CUDA 13.5 Windows release migration decision |
| `96` | PR `#99/#110/#113` planner; `0e3a4e3` `Z10B-09`; `eab2490` hetero MoE + HTTP E2E; `9b03439` `n_tensor_overrides` fail-closed (`zwaan_native_abi_lifecycle.cpp:348-351`) | none (`[]`) | External `@Alias4D` Windows `v0.1.0-beta.5` confirmation | Design/ABI decision on native `n_tensor_overrides` |

---

## 5. Owner Closure Candidates — Exact Acceptance-Criteria Evidence (Wave 1.2 Live GH Re-Audit)

*(ZERO remote issue closures executed. All four remain **`UNRESOLVED`** / `OPEN` remotely until `main` merge and explicit owner close action. Wave 1.2 verbatim re-audit of GH `#61` and `#39` confirmed: **`#60`** & **`#32`** are **`READY_TO_CLOSE_ON_MAIN_MERGE`**; **`#61`** is **`ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE`**; **`#39`** is **`KEEP_OPEN_MANDATORY_AC_REMAINING`**.)*

| Issue | Original GitHub Acceptance Criterion | Label | Verified Evidence |
| ---: | --- | :---: | --- |
| **`#60`** | Create `docs/architecture/compatibility-expansion-policy.md` | `MET` | PR `#113` (`4ddafffc`) |
| **`#60`** | Reference policy from `AGENTS.md` and roadmap docs | `MET` | `AGENTS.md:77` + `ec940cf` cross-links + docs sync |
| **`#60`** | Weekly SHA-pinned discovery workflow + `workflow_dispatch` | `MET` | `.github/workflows/compatibility-discovery.yml` (`contents: read`, `40`-char SHAs) |
| **`#60`** | Monitor archs, GGUF metadata, SafeTensors, quant, tokenizers, templates, backends | `MET` | `f099e33` `compatibility-registry.json` + `1f01bf4` `audit_registry_coverage` |
| **`#60`** | Compare against matrix & open issues; emit structured prioritized report | `MET` | `f953b45` (`159` archs) + `compatibility_discovery.py --self-test` PASS |
| **`#60`** | Security guardrails (read-only, no auto-PR/merge/release) | `MET` | `test_ci_workflows.py` PASS |
| **`#60`** | Online external Basalt format interoperability feed polling | `OPTIONAL` | Not polled online; owner approved closure on `main` merge (`READY_TO_CLOSE_ON_MAIN_MERGE`) |
| **`#32`** | Separate lossless vs explicit lossy quant; ratio, enc/dec BW, write amp, restore latency | `MET` | `eab2490` (`24/0`, `16 MiB` slabs incl. `16`-tok restore `us`) + `9b03439` (`SmolLM2-135M` real KV `5/0`, `0.000%` zeros, RLE/BP/BPXOR `0.992x` / `1.0076-1.0078` amp, `Q8_0` `1.882x` `cos=0.999970`, `Q4_0` `3.556x` `cos=0.992400`) |
| **`#32`** | Prefer existing GGML/runtime capabilities over custom formats | `MET` | `docs/research/z10f-kv-packing-eval.md`: `NO-GO` custom RLE/BP/BPXOR hot-path, `GO` opt-in `Q8_0`, `Q4_0` experimental off-default |
| **`#32`** | Temporary memory & numerical correctness checks | `MET` | Staging buffer noted for lossless RLE; bit-exact vs `cos`/`max_err` verified (`Q8_0` `6.738e-02`, `Q4_0` `1.071e+00`) |
| **`#32`** | Zstd/LZ4 entropy coding on multi-model cold host-spill dumps | `OPTIONAL` | Not run; deferred under zero-new-deps policy unless cold host-spill is justified (`READY_TO_CLOSE_ON_MAIN_MERGE`) |
| **`#32`** | Real-model GPU H2D/D2H transfer reduction & end-to-end reuse economics | `DEFERRED` | CPU KV dump only; GPU transfer economics unmeasured (local GPU thermal suspension) |
| **`#61`** | Standardize per-wave arch validation runner matrix (CPU, SM86, SM75) | `MET` | `z8_model_matrix_harness.py` + `z8-validation-report` (CPU/SM86) + `7003a00` SM75 `34`-ckpt (`33/34 OK`, `1/34 CPU_ONLY_OK`) + `07936c7` Wave B; resolves Comment 0 SM75 hold |
| **`#61`** | Enforce matched oracle methodology (plain CPU vs `CPU_REPACK`, matched vs cross-shape, `1579b02`) | `MET` | `z8_eval_metrics.cpp` + `z8_model_matrix_harness.py` (`mp.use_extra_bufts=false`, `z4_hetero_kv` cross-shape, Wave B `unmod` vs `pr33386` dense+MoE CPU) |
| **`#61`** | Emit JSON/MD diffs using exact 6-label taxonomy | `MET` | `718613f` `--diff-registry`; `f953b45` RC=0 (`Matched: 19 \| Promoted: 0 \| Drifted: 0 \| Missing: 0`) |
| **`#61`** | Gate promotion on real-model validation, tests, fail-closed behavior | `MET` | `tests/test_compatibility_registry.py` `9/9`; `plamo2` downgraded to `cpu_x86_64: PARTIAL` |
| **`#61`** | Schedule after `v0.1.0-beta.1` | `MET` | `beta.1` shipped `2026-12-20`; Z8/Z10-Final executed |
| **`#61`** | High-RAM `>=48 GB` `Qwen4-35B-A3B` `pp=2080` cell (literally `optional` in GH `#61`) | `OPTIONAL` | Local host `31 GiB` RAM; tracked as primary gate in `#28` (`ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE`) |
| **`#61`** | Per-wave `1579b02` oracle runs on future newly acquired Wave 2/3 real GGUFs | `DEFERRED` | Ongoing wave execution tracked under `#26`/`#51–#55` rather than missing `#61` harness deliverable |
| **`#39`** | Reproducible `2K, 8K, 16K, 32K, 64K` dense context-scaling suite (SM75) | `MET` | `7b1bb91` SM75 C4 `qwen25_q40` `5/5 OK` (`c65536=295.24 dec`, `kv=768 MiB`, `is_rtx_3050_ti: false`) |
| **`#39`** | `BENNY-9.3` expert-cache hit-rate sweep (in-domain / OOD) | `MET` | `7b1bb91` SM75 `BENNY-9.3` `7` strategies / `15` runs OK (`ec_hit_rate`, Fair-RR `+16.9pp` in-domain / `+11.8pp` OOD) |
| **`#39`** | Amortized-economics & migration validation tooling | `MET` | `tools/bench/state_reuse_and_benny_suite.py` (`433L` self-test PASS) + `803dbf8` ASan/LSan/UBSan paged KV `302/0` |
| **`#39`** | `6` live KV/prefix-cache reuse workloads & compatible-hit / cold-vs-warm / H2D/D2H metrics | `MANDATORY_REMAINING` | `c4_result.json` ran single-pass `2K–64K` + MoE expert-cache `BENNY-9.3`, NOT live `first/second/repeated/partial-mod/incompatible/migration` KV-reuse workloads |
| **`#39`** | Local RTX 3050 Ti SM86 `64K` cell & live `BENNY-9.3` MoE-CPU sweep | `DEFERRED` | Local `2K–32K` cold GPU verified; `64K` & MoE-CPU paused pending thermal maintenance |
| **`#39`** | Hybrid/recurrent long-context state-reuse arms (dep `#27`) | `MANDATORY_REMAINING` | Explicit dependency in GH `#39` body + Comment 0; blocked on `#27` real recurrent checkpoints, `plamo2` fix & post-NeoX re-check |
