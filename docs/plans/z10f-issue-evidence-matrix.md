# Z10-Final Canonical Issue-to-Evidence Matrix

- **Evaluated tree:** `sprint/z10f-inventory` synced to `sprint/z10f-integrated` @ `0f5fc9d81063004ca28bd060529245e03fd58dbb` (`origin/main` `b9894d9c72d5bb536492a3b91015d87205f4bf1c`; prior `e5c3b3f`, `65af057`, `f953b45`, `1dd2329`)
- **Live GitHub state (Wave 4C):** `35` open issues, `9` closed issues, `0` open PRs (**`0` remote issues closed**; `#60`/`#32` stay remote-open pending owner `main` merge). **Project #2 synced & verified across ALL 3 views (`views/1,2,3`):** `107` cards (`44/44` issues, `63/63` PRs), `66` cumulative edits + `PR #2`, `0` mismatches, `0` unexpected diffs, `0` open issues marked `Done`, `Auto-close issue` disabled.
- **ABI & substrate invariants (`0f5fc9d`):** **`47/47`** frozen core C99 ABI (`include/zwaan_engine.h`, `ZWAAN_ENGINE_ABI_VERSION = 1u`), **`57/57`** additive ext C99 ABI (`zwaan_encode.h: 8`, `zwaan_encdec.h: 10`, `zwaan_diffusion.h: 8`, `zwaan_mm.h: 11`, `zwaan_spec.h: 20`), unmodified upstream GGML `1579b02545274244eb159d204218d8dfab37baf0` (**`0` patches**, `pr33386` removed in `f43162f`).
- **Registry snapshot on disk (`docs/architecture/compatibility-registry.json`, baseline `44bf69d`):** `159` architectures — top-level `34/64/10/51`, `cpu_x86_64=35/64/9/51`, `cuda_sm75=33`, `cuda_sm86=7` *(parallel `@arch-inventory` Wave 4C commit updates the registry to `0f5fc9d`)*.
- **Hardware separation & CU spend:** All Colab Tesla T4 (`SM75`) results are strictly **`COLAB_INDEPENDENT_HW`** (`is_rtx_3050_ti: false`; cumulative F1 spend **`9.86 CU`**, balance **`994.79 CU`**, **`0` active sessions**). Local RTX 3050 Ti heavy CPU/GPU benchmarks remain suspended. `100 tok/s` is a research target only; zero unverified competitor claims.
- **Companion files:** [`z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json) · [`z10f-repo-debt-audit.md`](z10f-repo-debt-audit.md) · [`z10f-project2-reconciliation.md`](z10f-project2-reconciliation.md) · [`z10f-pr33386-removal-plan.md`](z10f-pr33386-removal-plan.md)

---

## 1. Status Summary (`35` Open Issues at `0f5fc9d`)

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

## 2. Key Integrated Evidence (`1dd2329 -> 0f5fc9d`)

| Commit(s) | Scope & Verified Evidence |
| --- | --- |
| `f43162f` | **Removed `pr33386` patch atomically** (`21` files, unmodified GGML `1579b02`, `0` patches, `ggml_patches=0` SBOM) |
| `0d65e5c` | Wave 1.2 applied `61` Project #2 edits + `PR #2`, audited `#61`/`#39` verbatim ACs |
| `e0eda0a`, `6b9ba72`, `06ec6c2` | Latent/asymmetric paged KV + `Q5_0` opt-in eval; Engram 3-tier budgeter + bounded async IO ring; hetero grouped `ExpertCache` pools |
| `6f3971b`, `d14b1f0`, `5491132`/`c389ddf`, `8630bb3`, `bf499e5` | `14` `ZERO-ABI` dense/GraniteSwitch/MLA-Next + `zwaan_sparse_indexer` + `zwaan_hc_ops`; `9` `D-SUB-4` internal + `zwaan_rel_pos_ops` + BitNet `I2_S`; `16`-arch `zwaan_mm.h` sidecar; `zwaan_encode`/`encdec`/`diffusion` ext ABIs + `plamo2` tok; unified `libzwaan_native_ext` |
| `0d9cd27` | Wave 1.3 SM75 ref parity vs `1579b02`: `gpt2` **`1.0/0.0` `16/16`** CPU+GPU, `falcon_h1` **`16/16` all 4 arms**, `plamo2` `Q4_0` confirmed upstream `[0]*16` / `100k` NaN |
| `e440ad4` | Wave 3A SM75: `pr33386`-free `ZWAAN_CPU_REPACK={0,1,native}` zero regression; `lfm2` **`16/16`** CPU `1.0/0.0` & GPU `0.99985414`; `plamo2` tok PASS + `Q8_0` `100k` NaN all 4 arms; `lfm3` **`121.22 dec / 2438.52 pp` GPU**; `bge_small`/`nomic_embed`/`jina_small`/`embeddinggemma` OK |
| `2cf0e7c`, `8e0872c` | Wave 3B/R3 SM75: `mobilellm` **`242.98/5455.79` GPU**; `flan_t5_small` OK; **`#39 qwen2_q40` 6-workload live KV-reuse OK** (`mig_rc=[0,0]`, `rep_vs_mig_mad=0.0`); `Qwen4-35B-A3B` **`25.50 tok/s` warm `8192/512` `32/32` exact vs `--cpu-moe oo=0`**, `swap_d=0`, `0` owner violations |
| `b4751be`, `3a10f1a` | Phase D SM75: `modernbert` (`ChrisGVE`) CPU-vs-GPU **`cos=0.99276699`**; `ec_slots` A/B/A cold page-cache artifact resolved (`aba_2_0 16.68` vs `aba_3_2048 17.17 tok/s`, `-2.9%`); `Qwen4` matched `512/2048/8192` (`16.21/12.44/18.11 tok/s`); `NativeMtpDrafter` `15/15 rc=0` (`50.0–100.0%` acc) |
| `c575d64`..`4817084`, `0f5fc9d` | Phase C/D Adaptive Speculative (`zwaan_spec.h` `20` ext symbols, `DFlash2`, default-OFF) + **Phase 2 SM75**: Bug #1 **`probe == load` FIXED** (`"missing DFlash2 tensor: enc_output_norm.weight"`), `AUTO` `15/15 rc=0`, `save_recurrent_snapshot` `xfer_us` exposed (`672–946 ms` auto, `399–803 ms` ngram, `2120–2714 ms` mtp). **`[UNVERIFIED]` gaps:** `ablation_groups` not reached (`max_wait_s=900`), `fallback_events=0` within `32`-tok horizon, `editing k=1 (blen=1, draft_len=0) pos=29` & `nl k=4 pos=1` divergences |

---

## 3. Complete 35-Issue Matrix at `0f5fc9d`

| # | Status (Sec.) | Primary Owner | Key Evidence / Remaining Blocker Summary |
| ---: | --- | --- | --- |
| `18` | `APPROVAL_BLOCKED` | `consolidator` | Risk 1 (`ec940cf`) + Risk 2 (`1f01bf4`) fixed; Risk 3 (`app_id: 15368`) & `protect-main` await maintainer |
| `26` | `UNRESOLVED` (`HW`) | `arch-dense` | `gpt2` `1.0/0.0`, `falcon_h1`/`lfm2` `16/16`, `lfm3`, `mobilellm`, `flan_t5`, `modernbert` `0.9928`, 4 embedders OK; `qwen2vl`/`bitnet` retest, `plamo2` ckpt, RTX 3050 Ti remain (§4) |
| `27` | `UNRESOLVED` (`HW`) | `arch-hybrid` | `falcon_h1`/`lfm2` `16/16`, `lfm3` real, `plamo2` upstream `1579b02` confirmed; clean `plamo2`, `Qwen3-Next`/`kimi-linear`, reuse sweeps (§4) |
| `28` | `HARDWARE_BLOCKED` | `external-hardware` | Real `Qwen4-35B-A3B` SM75 ran cleanly up to `8192/512` (`25.50 tok/s`, `32/32` vs `oo=0`, `swap_d=0`); primary gate `pp=2080 > 2048` needle retrieval still `NOT RUN` |
| `29` | `UNRESOLVED` (`HW`) | `native-exec` | **`pr33386` removed (`f43162f`)**, `ZWAAN_CPU_REPACK` verified, Engram 3-tier budgeter (`6b9ba72`); local RTX 3050 Ti Exp C/D & `d04_vs_base` tok-1 (§4) |
| `30` | `UNRESOLVED` (`APPR`) | `native-exec` | Latent/asym paged KV (`e0eda0a`), `qsa_kpool` COW, `#39` live mig `0.0`, ASan `302/0`; `RFC-Z9-ABI-01`/`Z10B-27`/`Z10B-48` gated (§4) |
| `31` | `APPROVAL_BLOCKED` | `maintainer-gate` | `status: blocked` on `#26/#27` semantics + `[ABI-APPROVAL-NEEDED #3]` format freeze |
| `32` | `UNRESOLVED` | `native-exec` | **`READY_TO_CLOSE_ON_MAIN_MERGE` (§5):** synth `24/0` + real `SmolLM2` KV `5/0` + `Q5_0` opt-in (`e0eda0a`); optional Zstd/LZ4 (§4) |
| `33` | `UNRESOLVED` (`APPR`,`HW`) | `native-exec` | `pr33386` removed (`f43162f`), native `Q4_0x8`/`Q4_Kx8` zero regression; `Z10B-43`/`44` & Win `>64` CPU (§4) |
| `34` | `UNRESOLVED` (`APPR`) | `native-exec` | Dispatch/autotuner + circuit breaker audit clean; error-910 check, `Z10B-34`, `Z10B-49` (§4) |
| `35` | `APPROVAL_BLOCKED` (`HW`) | `maintainer-gate` | Pure-GGML `fattn-mma-f16` `VKQ_C` repro done; upstream PR approval / optional L4/A100 profiling |
| `36` | `APPROVAL_BLOCKED` | `maintainer-gate` | Pure-GGML MMQ `src1_q8_1_padding` `initcheck` repro done; upstream PR approval |
| `37` | `UNRESOLVED` | `arch-hybrid` | Native `I2_S` loader (`d14b1f0`/`182de89`), `Q5_0` opt-in (`e0eda0a`), `Q4_0` off-default; `bitnet` SM75 retest & `Z10B-35` (§4) |
| `38` | `UNRESOLVED` (`HW`) | `colab-val` | SM75 C3/C5/Wave B/`Qwen4` matched `1579b02`; local RTX 3050 Ti 6-session & `nootxlm` second-reader (§4) |
| `39` | `UNRESOLVED` (`HW`) | `colab-val` | **`KEEP_OPEN_MANDATORY_AC_REMAINING` (§5):** Wave 3B `6`-workload live KV-reuse **PASSED**; `2` mandatory gaps left (`#27` hybrid + local `64K`) (§4) |
| `41` | `APPROVAL_BLOCKED` | `consolidator` | `1f01bf4` `generate_pep503_index.py`; GH Releases PEP 503 publish & SSE4.2 audit (maintainer/CI) |
| `42` | `HARDWARE_BLOCKED` | `external-hardware` | SM75 extensive; L4/A100/Blackwell, ROCm/HIP, `aarch64`, Windows SM75/80/89 & non-Qwen2, Mac unavailable |
| `43` | `APPROVAL_BLOCKED` | `consolidator` | `pr33386` removed (`f43162f`); G5 `argus.patch`/`argus_cache/csrc/**`/`llama_ref_*` deletion still approval-gated |
| `44` | `UNRESOLVED` (`HW`) | `native-exec` | Phase C/D Adaptive Speculative (`zwaan_spec.h`, `NativeMtpDrafter`, `AUTO` `15/15 rc=0`, `xfer_us` exposed, default-OFF); `ablation_groups`/fallback/diverge/multi-GPU (§4) |
| `45` | `UNRESOLVED` (`APPR`) | `native-exec` | `Z10B-31` + `Z10B-19` clean + pytest `0`-leak + ASan `3/3` RC=0; soak & `Z10B-27` gated (§4) |
| `49` | `APPROVAL_BLOCKED` | `consolidator` | `1f01bf4` `cuda-sharded-build.yml` draft; live GH Actions cold run needs maintainer push/PR |
| `50` | `APPROVAL_BLOCKED` | `consolidator` | `fa5018e` `Dockerfile.manylinux-cuda128` draft; GHCR publish & `@sha256` pin (maintainer) |
| `51` | `UNRESOLVED` (`HW`) | `arch-dense` | `deepseek32/4/41`, `glm-dsa/5-next`, `kimi-linear/k3/k31`, `mistral-large4`, latent paged KV synth done; real GGUFs vs `1579b02` (§4) |
| `52` | `UNRESOLVED` | `native-exec` | `Z10B-09`, latent/asym KV (`e0eda0a`), `qsa_kpool` COW, grouped EC (`06ec6c2`), ASan `302/0`; real multi-arch (§4) |
| `53` | `UNRESOLVED` (`HW`) | `arch-dense` | `zwaan_sparse_indexer`, `zwaan_rel_pos_ops`, `inkling2` SiTU/QK-clip done; real `MXFP4` GGUFs vs `1579b02` (§4) |
| `54` | `UNRESOLVED` (`HW`) | `arch-dense` | `52/52` tok + `kimi-k2` + **`plamo2` tok real PASS (`e440ad4`)**; remaining synth-only real GGUFs (§4) |
| `55` | `UNRESOLVED` (`HW`) | `arch-hybrid` | `zwaan_hc_ops`, `inkling2*`, `kimi-k3/k31`, `deepseek4/41`, `glm5-next`, `minimax-m3`, `nextn` fix, real `qwen4exp` `blk.40` MTP (§4) |
| `59` | `UNRESOLVED` | `arch-inventory` | Recurring umbrella program; `8` owner-verified community URLs tracked in `docs/community/outreach-tracker.md` (§4) |
| `60` | `UNRESOLVED` | `consolidator` | **`READY_TO_CLOSE_ON_MAIN_MERGE` (§5):** `6/6` core AC + guardrails `MET`; optional online Basalt omitted (§4) |
| `61` | `UNRESOLVED` (`HW`) | `colab-val` | **`ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE` (§5):** all 5 original deliverables `MET`; high-RAM `Qwen4 pp=2080` literally `optional` (§4) |
| `68` | `APPROVAL_BLOCKED` | `maintainer-gate` | `3/4` AC done; schema-v3 breaking retirement of `DEFAULT_KV_CACHE_TYPE="q4_0"` alongside `#43` |
| `69` | `UNRESOLVED` (`HW`) | `native-exec` | L1/SESSIONNAME/L3/L5/L8/`Z10B-12` + Wave A2 audit clean (`0` bare `expf`); Win L6 & CUDA 13.5 (§4) |
| `71` | `HARDWARE_BLOCKED` | `external-hardware` | Hosted `macos-15` CPU OK; physical Apple Silicon / Intel Mac Metal unavailable |
| `72` | `HARDWARE_BLOCKED` | `external-hardware` | Static study complete (`215de0e`); FerrousLLM `src/tiered.rs` is Windows-only Win32 |
| `96` | `UNRESOLVED` (`HW`) | `native-exec` | Planner/HTTP E2E + `n_tensor_overrides` fail-closed verified; `@Alias4D` Win `beta.5` & ABI (§4) |

---

## 4. Explicit 4-Bucket Breakdown for All `22` `UNRESOLVED` Issues

| # | `completed_ac` | `actionable_local_remaining` | `hw_external_blockers` | `owner_approval_blockers` |
| ---: | --- | --- | --- | --- |
| `26` | Wave 1–4B (`6f3971b`, `d14b1f0`, `5491132`/`c389ddf`, `8630bb3`, `44bf69d`); SM75 `gpt2` `1.0/0.0`, `falcon_h1`/`lfm2` `16/16`, `lfm3`, `mobilellm`, `flan_t5`, `modernbert` `0.9928`, 4 embedders OK | SM75 retest for `qwen2vl` (`88cbff0`) & `bitnet-b1.58` (`182de89`) when Colab authorized | Remaining synth-only real GGUFs (`MXFP4`/`NVFP4`); RTX 3050 Ti Gemma-4-26B | Clean `plamo2` ckpt decision (`mmnga` upstream-broken in `1579b02`) |
| `27` | `17301f1`/`44bf69d` NeoX; `falcon_h1`/`lfm2` `16/16`; `lfm3` real; `plamo2` upstream `1579b02` proof; `796cd8f` rollback; `ca3abb8` forks; ASan `302/0` | none (`[]`) | Clean non-`mmnga` `plamo2` ckpt; `Qwen3-Next`/`kimi-linear`; empirical reuse sweeps | none (`[]`) |
| `29` | `Z10B-07`/`17`, `Q4_Kx8`, `zwaan_dense_q40_bench`, Wave B (`493.87`/`323.28 GF`), **`f43162f` `pr33386` removed**, Wave 3A `ZWAAN_CPU_REPACK` OK, `6b9ba72` Engram | none (`[]`) | Local RTX 3050 Ti D-11 Exp C/D `#5/#7`; C5 `olmoe_q40_moecpu_d04_vs_base` tok-1 diff | none (`[]`) |
| `30` | `P4`, PR `#112`, `Z10B-29`, `Z10B-11`/`15` audit, `e0eda0a` latent/asym KV, `3f53262` migrate, `ca3abb8`/`f4e949f` `qsa_kpool`, `#39` live `0.0`, ASan `302/0` | none (`[]`) | none (`[]`) | `RFC-Z9-ABI-01`; `Z10B-27` (`[ABI-APPROVAL-NEEDED #2]`); `Z10B-48` |
| `32` | `eab2490` synth (`24/0`); `9b03439` `SmolLM2` real KV (`5/0`, `0.000%` zero, `0.992x` NO-GO lossless, `Q8_0` `1.882x`, `Q4_0` `3.556x`); `e0eda0a` `Q5_0` opt-in | none (`[]`) | GPU H2D/D2H economics unmeasured (thermal suspension) | `READY_TO_CLOSE_ON_MAIN_MERGE` (optional Zstd/LZ4 deferred) |
| `33` | `Z10B-04`, `Q4_Kx8`/`Q4_0x8`, **`f43162f` `pr33386` removed**, Wave 3A zero regression | none (`[]`) | Local CPU PGO/LTO suspended; Win `>64` CPU `SetThreadGroupAffinity` | `Z10B-43` upstream barrier PR; `Z10B-44` PGO/LTO gate |
| `34` | `45bc869` dispatch/autotuner (`69/0`); SM86 Graphs ON/OFF; `9b03439` circuit breaker audit clean | none (`[]`) | Multi-shape error-910 & warmup/`token_embd` pre-touch (post-maintenance) | `Z10B-34` CF-03 indirect MoE Graph; `Z10B-49` Basalt `cudaEventQuery` |
| `37` | CPU `bitnet`, `GGML_PREC_F32`, NeoX, `d14b1f0`/`182de89` `I2_S` loader, `e0eda0a` `Q5_0` opt-in, `Q4_0` off-default | `Z10B-35` asymmetric `K=Q8_0/V=Q4_0/Q5` eval | Real `bitnet-b1.58` SM75 retest (`182de89`); `0.5B` `Q4_0` KV PPL sweep | `D-SUB-4(g)` BitNet CUDA/`I2_S` scope decision |
| `38` | SM75 C3/C5/Wave B + `Qwen4-35B-A3B` matched `1579b02 --cpu-moe` (`22.47` mean / `25.50` peak `8192/512`, `32/32` vs `oo=0`) | none (`[]`) | Local RTX 3050 Ti Exp C & 6-session `Z,R,Z,R,Z,R`; `nootxlm` second-reader | none (`[]`) |
| `39` | SM75 C4 `2K..64K` (`5/5`), `BENNY-9.3` expert-cache (`15/15`), `state_reuse_and_benny_suite.py`, ASan `302/0`, **Wave 3B `6`-workload live KV-reuse OK (`mig_rc=[0,0]`, `mad=0.0`)** | none (`[]`) | Local RTX 3050 Ti `64K` & live `BENNY-9.3` MoE-CPU; `#27` hybrid/recurrent arms | `KEEP_OPEN_MANDATORY_AC_REMAINING` |
| `44` | PR `#112` Z9 synth; Phase C/D Adaptive Speculative (`zwaan_spec.h` `20` ext, `NativeMtpDrafter` `15/15 rc=0`, `AUTO` `15/15 rc=0`, Bug #1 fixed `af980fc`, `xfer_us` exposed, default-OFF) | Reduce `save_recurrent_snapshot` `xfer_us` (`2120–2714 ms` MTP); tune `adaptive_auto` fallback horizon (`0` trips in `32` tok) | Phase 2 `ablation_groups` (`repack=0/oo=0/fa=0/CPU ngl=0`) `[UNVERIFIED]`; multi-GPU unavailable | RFC approval for structured outputs / multi-node |
| `45` | `Z10B-31`, `// SAFETY:`, HTTP E2E, `Z10B-19` clean, pytest `0`-leak, ASan `3/3` RC=0 | none (`[]`) | Long-duration serving soak on post-maintenance host | `Z10B-27` HTTP `isolation_domain` (`[ABI-APPROVAL-NEEDED #2]`) |
| `51` | `deepseek2`/Kimi K2 + `6f3971b` (`deepseek32/4/41`, `glm-dsa/5-next`, `mistral-large4`) + `d14b1f0` (`kimi-linear/k3/k31`) + `e0eda0a` latent paged KV | none (`[]`) | Real released GGUF parity vs unmodified `1579b02` | `D-SUB-4(a)` escalation if ABI-touching |
| `52` | `Z10B-09`, `prune_shared`, hetero MoE `PagedKvCache`, `head_at(il)`, `e0eda0a` latent/asym KV, `qsa_kpool` COW, `06ec6c2` grouped EC, ASan `302/0` | none (`[]`) | Real multi-arch hetero validation (e.g. DeepSeek 4.1) & local GPU regression | none (`[]`) |
| `53` | Wave 1–2 primitives, `6f3971b` `zwaan_sparse_indexer`, `d14b1f0` `zwaan_rel_pos_ops` + `inkling2` SiTU/QK-clip, `MXFP4` fail-closed | none (`[]`) | Real `MXFP4` GGUFs & parity vs `1579b02` | `D-SUB-4(d)` `inkling2*` scope decision |
| `54` | `Z10B-10`, `52/52` tok, `kimi-k2`, **`8630bb3` `plamo2` tok real PASS (`e440ad4`)** | none (`[]`) | Real GGUFs for synth-only tokenizers (`llama-bpe`/`deepseek-*`/`tekken*`/`glm4`/`t5`/`kimi-k2`) | none (`[]`) |
| `55` | `6f3971b` `zwaan_hc_ops`, `d14b1f0` `inkling2*`/`kimi-k3/k31`, `107aad8` `nextn` fix, `3d60d24` real `qwen4exp` `blk.40` MTP | none (`[]`) | Released GGUFs for `inkling2*`, `deepseek4/4.1`, `glm5-next`, `kimi-k3/k31`, `minimax-m3`, `Qwen 3.8/Flash Next` | `D-SUB-4` decisions (`z10f-subsystem-abi-escalations.md`) |
| `59` | Waves 1–4B (`47/47` core + `57/57` ext, `pr33386` removed, `9.86 CU` SM75); `8` community URLs tracked | none (`[]`) | Tracks downstream HW-gated wave issues (`#26–#29`, `#51–#55`, `#61`) | Recurring 2-sprint program — never auto-closed |
| `60` | PR `#113` policy; `AGENTS.md:77`; SHA-pinned weekly workflow; `f099e33` + `1f01bf4`; tests PASS | none (`[]`) | none (`[]`) | `READY_TO_CLOSE_ON_MAIN_MERGE` (optional online Basalt omitted) |
| `61` | `--diff-registry` (`0` drift); SM75 `34`-ckpt + Wave B + `Qwen4` matched; `z8_eval_metrics.cpp` oracle; `plamo2` `PARTIAL` | none (`[]`) | Optional `>=48 GB` RAM `Qwen4 pp=2080`; ongoing Wave 2/3 per-ckpt oracle (`#26/#51–#55`) | `ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE` |
| `69` | L1/SESSIONNAME/L3/L5/L8/`Z10B-12`; `windows_cpu.rs` & `gpu.rs:580-615` clean (`0` bare `expf`) | none (`[]`) | Physical Windows L6 MSVC `/arch:AVX2` scalar CRT `expf` trace (`Z10B-47`) | Separate CUDA 13.5 Windows release migration decision |
| `96` | PR `#99/#110/#113` planner; `Z10B-09`; hetero MoE + HTTP E2E; `n_tensor_overrides` fail-closed | none (`[]`) | External `@Alias4D` Windows `v0.1.0-beta.5` confirmation | Design/ABI decision on native `n_tensor_overrides` |

---

## 5. Owner Closure Candidates — Exact Acceptance-Criteria Evidence (Wave 4C)

*(ZERO remote issue closures executed. All four remain **`UNRESOLVED`** / `OPEN` remotely until `main` merge and explicit owner close action.)*

| Issue | Original GitHub Acceptance Criterion | Label | Verified Evidence |
| ---: | --- | :---: | --- |
| **`#60`** | Create `docs/architecture/compatibility-expansion-policy.md` | `MET` | PR `#113` (`4ddafffc`) |
| **`#60`** | Reference policy from `AGENTS.md` and roadmap docs | `MET` | `AGENTS.md:77` + `ec940cf` cross-links + docs sync |
| **`#60`** | Weekly SHA-pinned discovery workflow + `workflow_dispatch` | `MET` | `.github/workflows/compatibility-discovery.yml` (`contents: read`, `40`-char SHAs) |
| **`#60`** | Monitor archs, GGUF metadata, SafeTensors, quant, tokenizers, templates, backends | `MET` | `f099e33` `compatibility-registry.json` + `1f01bf4` `audit_registry_coverage` |
| **`#60`** | Compare against matrix & open issues; emit structured prioritized report | `MET` | `f953b45` (`159` archs) + `compatibility_discovery.py --self-test` PASS |
| **`#60`** | Security guardrails (read-only, no auto-PR/merge/release) | `MET` | `test_ci_workflows.py` PASS |
| **`#60`** | Online external Basalt format interoperability feed polling | `OPTIONAL` | Not polled online; `READY_TO_CLOSE_ON_MAIN_MERGE` |
| **`#32`** | Separate lossless vs explicit lossy quant; ratio, enc/dec BW, write amp, restore latency | `MET` | `eab2490` (`24/0`) + `9b03439` (`SmolLM2` real KV `5/0`, `0.000%` zeros, `0.992x` NO-GO lossless, `Q8_0` `1.882x`, `Q4_0` `3.556x`) + `e0eda0a` `Q5_0` opt-in |
| **`#32`** | Prefer existing GGML/runtime capabilities over custom formats | `MET` | `docs/research/z10f-kv-packing-eval.md`: `NO-GO` custom RLE/BP/BPXOR, `GO` opt-in `Q8_0`, `Q4_0` off-default |
| **`#32`** | Temporary memory & numerical correctness checks | `MET` | Staging buffer noted; bit-exact vs `cos`/`max_err` verified |
| **`#32`** | Zstd/LZ4 entropy coding on multi-model cold host-spill dumps | `OPTIONAL` | Deferred under zero-new-deps policy (`READY_TO_CLOSE_ON_MAIN_MERGE`) |
| **`#32`** | Real-model GPU H2D/D2H transfer reduction & end-to-end reuse economics | `DEFERRED` | CPU KV dump only; thermal suspension |
| **`#61`** | Standardize per-wave arch validation runner matrix (CPU, SM86, SM75) | `MET` | `z8_model_matrix_harness.py` + `z8-validation-report` + `7003a00` SM75 `34`-ckpt + `07936c7` Wave B |
| **`#61`** | Enforce matched oracle methodology (plain CPU vs `CPU_REPACK`, matched vs cross-shape, `1579b02`) | `MET` | `z8_eval_metrics.cpp` + `z8_model_matrix_harness.py` (`mp.use_extra_bufts=false`, cross-shape, Wave B) |
| **`#61`** | Emit JSON/MD diffs using exact 6-label taxonomy | `MET` | `718613f` `--diff-registry`; `0` drift |
| **`#61`** | Gate promotion on real-model validation, tests, fail-closed behavior | `MET` | `tests/test_compatibility_registry.py` `9/9`; `plamo2` `PARTIAL` |
| **`#61`** | Schedule after `v0.1.0-beta.1` | `MET` | `beta.1` shipped `2026-12-20`; Z8/Z10-Final executed |
| **`#61`** | High-RAM `>=48 GB` `Qwen4-35B-A3B` `pp=2080` cell (literally `optional` in GH `#61`) | `OPTIONAL` | Tracked as primary gate in `#28` (`ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE`) |
| **`#61`** | Per-wave `1579b02` oracle runs on future newly acquired Wave 2/3 real GGUFs | `DEFERRED` | Ongoing wave execution tracked under `#26`/`#51–#55` |
| **`#39`** | Reproducible `2K, 8K, 16K, 32K, 64K` dense context-scaling suite (SM75) | `MET` | `7b1bb91` SM75 C4 `qwen25_q40` `5/5 OK` (`c65536=295.24 dec`, `kv=768 MiB`) |
| **`#39`** | `BENNY-9.3` expert-cache hit-rate sweep (in-domain / OOD) | `MET` | `7b1bb91` SM75 `BENNY-9.3` `7` strategies / `15` runs OK |
| **`#39`** | Amortized-economics & migration validation tooling | `MET` | `state_reuse_and_benny_suite.py` (`433L`) + ASan `302/0` |
| **`#39`** | `6` live KV/prefix-cache reuse workloads & compatible-hit / cold-vs-warm / H2D/D2H metrics | `MET` | `2cf0e7c` Wave 3B SM75 `#39 qwen2_q40` OK (`mig_rc=[0,0]`, `rep_vs_mig_mad=0.0`, `mig_d2h=8`, `mig_h2d=8`, `reused_full=128`, `reused_part=64`, `incompat_rc=[1,1]`) |
| **`#39`** | Local RTX 3050 Ti SM86 `64K` cell & live `BENNY-9.3` MoE-CPU sweep | `DEFERRED` | Local `2K–32K` cold GPU verified; `64K` & MoE-CPU paused pending thermal maintenance |
| **`#39`** | Hybrid/recurrent long-context state-reuse arms (dep `#27`) | `MANDATORY_REMAINING` | Explicit dependency in GH `#39` body + Comment 0 (`KEEP_OPEN_MANDATORY_AC_REMAINING`) |
