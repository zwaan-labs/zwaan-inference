# Z10-Final — GitHub Project #2 Reconciliation (`Zwaan Development`)

- **Target board:** [`zwaan-labs` Project #2 — `Zwaan Development`](https://github.com/orgs/zwaan-labs/projects/2) (`PVT_kwDOFhLmYs4BwSTb`, public, open)
- **Evaluated repo tree:** `0f5fc9d81063004ca28bd060529245e03fd58dbb` (Wave 4C; prior `1dd2329` / `0d65e5c` applied `61` edits + `PR #2`)
- **Mode:** **`APPLIED_AND_VERIFIED_WAVE_4C`** — **`5/5` Wave 4C edits applied & post-apply verified** (`66` cumulative edits + `PR #2` add), **`0` mismatches, `0` unexpected diffs, `0` open issues marked `Done`, `0` remote issues closed**, `Auto-close issue` confirmed **`enabled=false`**.
- **Machine-readable audit log:** [`z10f-project2-reconciliation.json`](z10f-project2-reconciliation.json) (exact `PVTI_*`/`PVTSSF_*`/option IDs, before/after values, `rc`, timings).

---

## 1. Live Verification Across ALL 3 Views (`views/1`, `views/2`, `views/3`)

| View | ID | Layout | Filter | Verified Cards After | Notes |
| --- | --- | --- | --- | ---: | --- |
| [`views/1`](https://github.com/orgs/zwaan-labs/projects/2/views/1) `Development Board` | `PVTV_lADOFhLmYs4BwSTbzgNDhro` | `BOARD_LAYOUT` | `-label:dependencies -status:Done` | **`35`** | `Testing: 19, In Review: 8, Backlog: 6, In Progress: 2` (`0` `Inbox`/`Ready`/`Done`) |
| [`views/2`](https://github.com/orgs/zwaan-labs/projects/2/views/2) `Dependencies` | `PVTV_lADOFhLmYs4BwSTbzgNDicA` | `TABLE_LAYOUT` | `label:dependencies` | **`14`** | PRs `#3–#12` (closed-unmerged) & `#85–#88` (merged), all `Done` |
| [`views/3`](https://github.com/orgs/zwaan-labs/projects/2/views/3) `New Features / Roadmap` | `PVTV_lADOFhLmYs4BwSTbzgNExRA` | `TABLE_LAYOUT` | `-label:dependencies -status:Done` | **`35`** | `0` missing `Status`/`Priority`/`Area`/`Target Release`/`Hardware Required`; `11` unset `Difficulty` (`#49–#55, #59–#61, #96`) left non-speculative |

---

## 2. Board Totals & Status Shift (Wave 4C)

| Metric | Prior (`1dd2329` post-Wave 1.2) | Final (`0f5fc9d` post-Wave 4C) | Verified Result |
| --- | ---: | ---: | --- |
| **Total cards** | `107` | **`107`** | `44/44` issues + `63/63` PRs (`0` missing, `0` dupes, `0` drafts) |
| **All-card `Status`** | `Done: 72, Testing: 17, In Review: 8, Backlog: 8, In Progress: 2` | **`Done: 72, Testing: 19, In Review: 8, Backlog: 6, In Progress: 2`** | `#44` & `#55` moved `Backlog -> Testing` |
| **Open issues (`35`)** | `Testing: 17, In Review: 8, Backlog: 8, In Progress: 2` | **`Testing: 19, In Review: 8, Backlog: 6, In Progress: 2`** | **`0` open issues `Done`; `0` remote closures** |
| **Open-issue `Hardware Required`** | Mixed | **`NVIDIA GPU: 15, None (CPU only): 14, NVIDIA GPU ≥ 8 GB: 3, Windows: 2, Apple Silicon: 1`** | `#28 -> ≥8 GB`, `#44 -> NVIDIA GPU`, `#72 -> Windows` |
| **Closed issues (`9`)** | `Done: 9` | **`Done: 9`** | Preserved |
| **`Auto-close issue`** | `enabled=false` | **`enabled=false`** | Kept disabled (`PWF_lADOFhLmYs4BwSTbzghTEpc`) |

---

## 3. Wave 4C Applied Field Updates (`5/5`, Verified Post-Apply)

| # | Issue | Item ID | Field | Before | After (Verified) | Evidence Basis | `rc` |
| ---: | --- | --- | --- | --- | --- | --- | ---: |
| `1` | `#28` | `PVTI_lADOFhLmYs4BwSTbzhTE7VY` | `Hardware Required` | `NVIDIA GPU` | **`NVIDIA GPU ≥ 8 GB`** | Real Qwen4-35B-A3B ran on SM75 T4 15 GiB + 51 GiB RAM (pp=2080 still gated) | `0` |
| `2` | `#44` | `PVTI_lADOFhLmYs4BwSTbzhTE9I0` | `Status` | `Backlog` | **`Testing`** | Phase C/D Adaptive Speculative (zwaan_spec.h, NativeMtpDrafter, N-gram, DFlash2, 15/15 rc=0 real Qwen4 SM75, default-OFF) | `0` |
| `3` | `#44` | `PVTI_lADOFhLmYs4BwSTbzhTE9I0` | `Hardware Required` | `None (CPU only)` | **`NVIDIA GPU`** | Real Qwen4-35B-A3B speculative + future multi-GPU serving requires NVIDIA GPU | `0` |
| `4` | `#55` | `PVTI_lADOFhLmYs4BwSTbzhTODiA` | `Status` | `Backlog` | **`Testing`** | Wave 1.5/1.6 implemented HC ops, inkling2*, kimi-k3/k31, deepseek4/41, glm5-next, minimax-m3, nextn fix, real qwen4exp blk.40 MTP | `0` |
| `5` | `#72` | `PVTI_lADOFhLmYs4BwSTbzhT3y9s` | `Hardware Required` | `NVIDIA GPU` | **`Windows`** | FerrousLLM src/tiered.rs is Windows-only Win32 (CreateFileW/VirtualAlloc/FILE_FLAG_NO_BUFFERING) | `0` |

*(Prior Wave 1.2 log of `61/61` field edits + `PR #2` add `PVTI_lADOFhLmYs4BwSTbzhVkNeg` is preserved verbatim inside [`z10f-project2-reconciliation.json`](z10f-project2-reconciliation.json) `applied_changes`.)*

---

## 4. Advisory / Owner-Gated Notes

- **Community outreach tracking:** `8` owner-verified external URLs (Reddit `r/LocalAIStack`, `r/LLMDevs`, `r/LocalLLM`, 2× `dev.to`, HN `51060326`, HF `194459` & `194039`) are maintained under `docs/community/outreach-tracker.md` (`@docs-community` Wave 4C; zero fabricated metrics).
- **Missing `Target Release` options (owner-gated):** `v0.1.0-beta.3`, `v0.1.0-beta.4`, `v0.1.0-beta.5`, `v0.1.0`.
- **Closed-unmerged PRs (`#3–#12, #80`):** Marked `Done` by built-in `Item closed` workflow (documentary note; unchanged).
- **Issue closures (NOT executed):** `#60` & `#32` `READY_TO_CLOSE_ON_MAIN_MERGE`; `#61` `ALL_CORE_AC_MET_OWNER_CLOSE_CANDIDATE`; `#39` `KEEP_OPEN_MANDATORY_AC_REMAINING` (`2` mandatory gaps left after Wave 3B `6`-workload pass).
- **Milestone drift:** `Z10-A` holds `8` open (`#29, #33–#36, #38, #39, #72`), `Z7.7` holds `3` (`#45, #69, #96`), `Z8` holds `14`.
