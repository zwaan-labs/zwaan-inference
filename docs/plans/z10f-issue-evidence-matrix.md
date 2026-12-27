# Z10-Final Canonical Issue-to-Evidence Matrix

- **Evaluated tree:** `sprint/z10f-inventory` synced to `sprint/z10f-integrated` @ `65af0573717dafb582442a9cd17ddd1931d7e572` (`origin/main` `b9894d9c72d5bb536492a3b91015d87205f4bf1c`; prior `e5c3b3f`, `600500b`, `5031112`)
- **Live GitHub query:** `gh issue list --state open --limit 200` -> **`35` open issues**; `gh pr list --state open --limit 50` -> **`0` open PRs** (read-only; zero remote mutations)
- **Companion files:** [`z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json) · [`z10f-repo-debt-audit.md`](z10f-repo-debt-audit.md) · [`z10f-project2-reconciliation.md`](z10f-project2-reconciliation.md)
- **Transparency on the "all 35 resolved" goal:** Every local and Colab-reachable engineering fix in Z10-Final is implemented and verified at `65af057`. **Zero issues are falsely closed:** `9` are genuinely `APPROVAL_BLOCKED`, `4` are genuinely `HARDWARE_BLOCKED`, and `22` remain `UNRESOLVED` due to unavailable physical hardware (incl. local RTX 3050 Ti cooling maintenance), upstream oracle runs, or unimplemented optional/research scope (`#32, #39, #60, #61` are flagged as owner closure candidates in §4).
- **Hardware separation:** All Colab Tesla T4 (`SM75`) results (`7b1bb91`, `600500b`, `7003a00`) are strictly independent (`is_rtx_3050_ti: false`; cumulative CU delta `3.18 CU`; `session_terminated: true`).

---

## 1. Status Summary (`35` Open Issues at `65af057`)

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

## 2. Key Integrated Evidence (`e5c3b3f -> 65af057`)

| Commit | Scope & Verified Evidence |
| --- | --- |
| `1f01bf4` | CI/Docker/REUSE/packaging parity (`windows-ci.yml` `pr33386`, `cuda-sharded-build.yml` `#49`, `generate_pep503_index.py` `#41`, `pr_policy_check.py` Risk 2 `#18`, `audit_registry_coverage` `#60`, security/consolidation reports) |
| `98d13c5` | Wave-2 dense/MoE/MLA families (`+24` archs), `kimi-k2` pretokenizer, `MXFP4` fail-closed |
| `61be727` | Wired `rwkv6qwen2`, `arwkv7`, `plamo2`, and CPU `bitnet` E2E + ABI escalation RFC |
| `5031112` | `ZwaanBlockQ4_Kx8` repack, top-k logits dump, Rust `// SAFETY:` (`114`+`9`) + `#![deny(clippy::undocumented_unsafe_blocks)]`, `Z10B-31` |
| `718613f` | `#61` `tools/validation/z8_model_matrix_harness.py --diff-registry` aligned with `compatibility-registry.json` |
| `eab2490` | `#29` (`Z10B-07` Optimus selection + `Z10B-17`), `#32` (`test_zwaan_kv_codec_eval` `24/0`, `z10f-kv-packing-eval.md`), `#45`/`#96` loopback `zwaand` MoE HTTP E2E, `#52`/`#96` hetero MoE mixed-KV `PagedKvCache` test |
| `fa5018e` | `nightly.yml` ASan/UBSan paged KV (`302/0`), `ci.yml` `EC_PROD_SRCS` sync, `docker/Dockerfile.manylinux-cuda128` draft (`#50`) |
| `7f0a552` | Real HF norm tensor names for `falcon-h1`, `plamo2`, `rwkv6`, `rwkv7` |
| `f2bc25d` | Per-layer query-head probe for `openelm` + `gpt2` parity test |
| `0454c16`, `53677cf` | `ZwaanBlockQ4_Kx8` SIMD overhaul (pre-decoded transposed scales, lifted `madd_epi16`, 2-tile AVX-512, overflow guard) |
| `7003a00` | Colab SM75 closure-recheck (`is_rtx_3050_ti: false`): combined **`33/34 OK`**, **`1/34 CPU_ONLY_OK`** (`plamo2`), `0/34` crashes; `Q4_Kx8` bit-exact `77e4d280e5e8412f` (`no_ec` `104.89/42.14`, `ec256` `108.18/42.43 tok/s`) beating `ggml_repack` & `pr33386`; `gpt2` `f16==f32` KV diagnosis |
| `75af2aa` | Canonical `compatibility-registry.json` (`159` archs: **`34` `VERIFIED_REAL_MODEL` / `64` `VERIFIED_SYNTHETIC` / `10` `PARTIAL` / `51` `UNSUPPORTED`**) |
| `65af057` | `test_zwaan_z8_arch_expansion` refreshed fail-closed list: **`55 PASS, 0 FAIL`** |

---

## 3. Complete 35-Issue Matrix at `65af057`

| # | Status (Sec.) | Locally/Colab Done? | Honest Remaining Blocker / Acceptance Criteria |
| ---: | --- | :---: | --- |
| `18` | `APPROVAL_BLOCKED` | Yes (Risk 1+2) | Risk 3 (dedicated App / outside-collaborator approval for `app_id: 15368`) & `protect-main` gate (maintainer) |
| `26` | `UNRESOLVED` (`HW`) | Partial (`34` real) | `10` `PARTIAL` / `51` `UNSUPPORTED` archs, `MXFP4`/`NVFP4`, `plamo2` GPU non-finite, `gpt2` `llama-cli` check, local RTX 3050 Ti Gemma-4-26B |
| `27` | `UNRESOLVED` (`HW`) | Partial (14 E2E) | `plamo2` GPU non-finite, remaining real recurrent checkpoints (`Qwen3-Next` >10 GB, `kimi-linear`), empirical reuse sweeps |
| `28` | `HARDWARE_BLOCKED` | Code ready | Primary gate: real `Qwen4-35B-A3B` `pp=2080 > 2048` on `>=48 GB` RAM host (local host 31 GiB) |
| `29` | `UNRESOLVED` (`HW`) | Partial (`Q4_Kx8`!) | Local RTX 3050 Ti Exp C & Exp D `#5/#7`; C5 `d04_vs_base` tok-1 diff; owner decision on `pr33386` removal (`REMOVAL_CANDIDATE` for MoE) |
| `30` | `UNRESOLVED` (`APPR`) | Partial (`P4`+Z9) | `Z10B-11`/`Z10B-15`, `RFC-Z9-ABI-01`, `Z10B-27` (`[ABI-APPROVAL-NEEDED #2]`), `Z10B-48` indirect block-table paged FA |
| `31` | `APPROVAL_BLOCKED` | Blocked | `status: blocked` on `#26/#27` semantics + `[ABI-APPROVAL-NEEDED #3]` format freeze |
| `32` | `UNRESOLVED` | Yes (synth RFC) | **Closure candidate:** `eab2490` `24/0` `NO-GO` custom RLE/BP, `GO` opt-in `Q8_0`; real-model KV dump sparsity check not run |
| `33` | `UNRESOLVED` (`APPR`,`HW`) | Partial (SIMD!) | `Z10B-44` PGO/LTO A/B (local suspended / gated), `Z10B-43` upstream barrier PR (gated), Win `>64` CPU affinity (HW) |
| `34` | `UNRESOLVED` (`APPR`) | Partial | Multi-shape continuous-batching error-910 check, warmup pre-touch, `Z10B-34` CF-03, `Z10B-49` (gated) |
| `35` | `APPROVAL_BLOCKED` (`HW`) | Repro done | Upstream `ggml-cuda` `fattn-mma-f16` `VKQ_C` FP16 accum PR approval; optional L4/A100 profiling |
| `36` | `APPROVAL_BLOCKED` | Repro done | Upstream `ggml-cuda` MMQ `src1_q8_1_padding` `initcheck` zero-extra-launch PR approval |
| `37` | `UNRESOLVED` | Partial (CPU `bitnet`) | BitNet CUDA/`I2_S` substrate gap, `Z10B-35` asym `K=Q8_0/V=Q4_0/Q5`, `0.5B` `Q4_0` KV quality research |
| `38` | `UNRESOLVED` (`HW`) | Partial (SM75 C3/C5) | Post-maintenance local RTX 3050 Ti Exp C & 6-session `Z,R,Z,R,Z,R`; `nootxlm` second-reader run |
| `39` | `UNRESOLVED` (`HW`) | Partial (SM75 C4) | **Closure candidate:** SM75 `2K..64K` `5/5` + `BENNY-9.3` `15/15`; local RTX 3050 Ti & `#27` hybrid arms pending |
| `41` | `APPROVAL_BLOCKED` | Yes (indexer) | `1f01bf4` `generate_pep503_index.py`; GH Releases PEP 503 publishing & SSE4.2 audit (maintainer/CI) |
| `42` | `HARDWARE_BLOCKED` | SM75 done | Physical L4/A100/Blackwell, ROCm/HIP, `aarch64`, Windows SM75/80/89 & non-Qwen2, Mac |
| `43` | `APPROVAL_BLOCKED` | Blocked | G5 `llama.cpp`/`ARGUS` deletion gated on `#26/#27/#28`, independent oracles, maintainer approval |
| `44` | `UNRESOLVED` (`HW`) | Partial (Z9 synth) | Structured outputs, MTP/draft research, real multi-GPU/multi-node serving (HW) |
| `45` | `UNRESOLVED` (`APPR`) | Partial (`Z10B-31`!) | `Z10B-19`, long-duration soak post-maintenance, `Z10B-27` HTTP `isolation_domain` (`[ABI-APPROVAL-NEEDED #2]`) |
| `49` | `APPROVAL_BLOCKED` | Yes (workflow) | `1f01bf4` `cuda-sharded-build.yml` draft; live GH Actions cold run needs maintainer push/PR |
| `50` | `APPROVAL_BLOCKED` | Yes (Dockerfile) | `fa5018e` `Dockerfile.manylinux-cuda128` draft; GHCR publish & `@sha256` CI pin (maintainer) |
| `51` | `UNRESOLVED` (`HW`) | Partial (synth) | `PagedKvCache` latent slab, `deepseek32`/`kimi-*`/`glm-dsa`/`glm5-next`/`mistral-large4`, real GGUF parity |
| `52` | `UNRESOLVED` | Partial (`Z10B-09`!) | `eab2490` hetero MoE mixed-KV `PagedKvCache` test done; real multi-arch validation & local GPU regression |
| `53` | `UNRESOLVED` (`HW`) | Partial (Wave 1-2) | Real `MXFP4` GGUF (`mul_mat_id`), `inkling2` rel-pos bias/SiTU, non-Qwen sparse indexers, real GGUF parity |
| `54` | `UNRESOLVED` (`HW`) | Partial (`kimi-k2`) | Real released checkpoints for synthetic-only tokenizers (`llama-bpe`/`deepseek-*`/`tekken*`/`glm4`/`t5`/`kimi-k2`) |
| `55` | `UNRESOLVED` (`HW`) | Partial | Released GGUF tracking in `compatibility-registry.json`; looped-block / hyper-conn primitives or escalation |
| `59` | `UNRESOLVED` | Active umbrella | Recurring 2-sprint Architecture & Compatibility Expansion Wave Program |
| `60` | `UNRESOLVED` | Yes (5/6 AC) | **Strongest closure candidate:** only external Basalt feed not polled online (`1f01bf4` added `audit_registry_coverage`) |
| `61` | `UNRESOLVED` (`HW`) | Yes (SM75 `33/34`) | **Closure candidate:** `718613f` `--diff-registry` done; optional `>=48 GB` RAM `Qwen4 pp=2080` & `1579b02` oracle parity |
| `68` | `APPROVAL_BLOCKED` | Yes (3/4 AC) | Schema-v3 breaking retirement of `DEFAULT_KV_CACHE_TYPE="q4_0"` alongside `#43` (maintainer) |
| `69` | `UNRESOLVED` (`HW`) | Partial (L1/3/5/8) | Windows L2 polish (`model_name`/cache/`device_id`), CUDA 13.5 eval, L6 MSVC `expf` on Win HW |
| `71` | `HARDWARE_BLOCKED` | CI CPU OK | Physical Apple Silicon / Intel Mac Metal runtime, UMA, signing/notarization, Intel EOL |
| `72` | `HARDWARE_BLOCKED` | Study done | FerrousLLM `src/tiered.rs` is Windows-only Win32; requires Windows host for matched runtime benchmark |
| `96` | `UNRESOLVED` (`HW`) | Partial (E2E!) | External `@Alias4D` Windows `beta.5` check & `n_tensor_overrides` (`zwaan_native_abi_lifecycle.cpp:348`) |

---

## 4. Owner Closure Candidates (No Automatic Closures Performed)

1. **`#60` (strongest):** Policy doc, `AGENTS.md:77`, weekly workflow, `compatibility-registry.json` fail-loud (`f099e33`), and `audit_registry_coverage` (`1f01bf4`) all complete; only external Basalt polling omitted.
2. **`#32` (strong):** `eab2490` synthetic KV packing evaluation complete (`24/0`, `NO-GO` custom RLE/BP, `GO` opt-in `Q8_0`, `Q4_0` experimental off-default); real-model KV dump sparsity check not run.
3. **`#61` (conditional):** `718613f` `--diff-registry` + `7003a00` SM75 `34`-checkpoint matrix (`33/34 OK`, `1/34 CPU_ONLY_OK`) + `16/16` C++ suites complete; optional `>=48 GB` RAM `Qwen4 pp=2080` & `1579b02` oracle parity remain.
4. **`#39` (conditional):** SM75 C4 `2K..64K` (`5/5 OK`) & `BENNY-9.3` (`15/15 OK`) complete; local RTX 3050 Ti & `#27` hybrid arms remain.
