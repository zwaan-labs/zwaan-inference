# Z10-Final — GitHub Project #2 Reconciliation (`Zwaan Development`)

- **Target board:** [`zwaan-labs` Project #2 — `Zwaan Development`](https://github.com/orgs/zwaan-labs/projects/2) (`PVT_kwDOFhLmYs4BwSTb`, public, open)
- **Evaluated repo tree:** `5031112` (cross-checked against [`z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json) & [`../architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) [`159` archs: `7` real, `65` synth, `10` partial, `77` unsupported])
- **Mode:** **STRICTLY READ-ONLY remotely.** Zero remote project edits, zero issue closures, zero release/tag/ruleset mutations performed.
- **Ready-to-apply update plan:** [`z10f-project2-reconciliation.json`](z10f-project2-reconciliation.json) (`61` field updates, exact `PVTI_*`/`PVTSSF_*`/option IDs, **`0` `Done` promotions for open issues**).

---

## 1. Board Inventory vs Repository Truth

| Metric | Board (`Project #2`) | Repository (`gh`) | Delta / Finding |
| --- | ---: | ---: | --- |
| **Total cards** | `106` | `107` (`44` issues + `63` PRs) | **`1` missing card:** `PR #2` (`MERGED` `2026-12-18`, predates `Auto-add`) |
| **Issues** | `44` (`35` open, `9` closed) | `44` (`35` open, `9` closed) | **`0` missing, `0` orphans, `0` duplicates** |
| **Pull requests** | `62` (`0` open) | `63` (`0` open, `52` merged, `11` closed-unmerged) | **`11` closed-unmerged PRs (`#3–#12, #80`) marked `Done`** by `Item closed` |
| **Draft cards** | `0` | — | Clean |
| **Status counts** | `Done: 71`, `Backlog: 19`, `Testing: 6`, `Inbox: 5`, `In Review: 3`, `Ready: 1`, `In Progress: 1` | — | **`23` open issues have stale statuses** vs `5031112` |
| **PR custom fields** | `51` missing `Priority`, `50` missing `Area`, `61` missing `Target Release` | — | Expected (`Auto-add` cannot populate custom fields); leave low-priority |

---

## 2. Drift Categories Detected

1. **Stale `Inbox` cards (`5`):** `#18` (`ec940cf` + `1f01bf4` Risk 1 & 2), `#32` (KV packing RFC), `#37` (`61be727` CPU `bitnet` E2E + `Q4_0` KV PPL), `#44` (Z9 synthetic PR `#112`), `#96` (PR `#99`/`#110`/`#113` + `0e3a4e3` `Z10B-09`, missing `Priority`/`Area`/`Target Release`/`Hardware Required`).
2. **Stale `Status` on active/research issues (`18` more):** `#29, #30, #33, #34, #38, #39, #45, #51, #53, #54, #61, #69` -> `Testing`; `#41` (`generate_pep503_index.py`), `#49` (`cuda-sharded-build.yml`), `#60` (policy + workflow + registry + `1f01bf4` coverage audit) -> `In Review`; `#59` (recurring wave) -> `In Progress`; `#35, #36` (pure upstream `ggml-cuda`, `APPROVAL_BLOCKED`, no local test loop) -> `Backlog`. **Zero open issues proposed for `Done`.**
3. **Priority mismatches vs `priority:*` labels (`7` proposed):**
   - Open: `#49` (`P2 -> P3`), `#50` (`P2 -> P3`), `#72` (`P2 -> P3`), `#96` (`NONE -> P2`).
   - Closed (historical backfill, keep `Done`): `#67` (`P1 -> P3`), `#81` (`NONE -> P2`), `#94` (`NONE -> P3`). *(Note: `#48` closed with board `P1` and no repo `priority:*` label — left unchanged.)*
4. **Stale `Target Release` values (`13` proposed + missing options):**
   - **`#26`, `#27`, `#28`, `#52`** are OPEN yet still tagged `v0.1.0-beta.1` (released `2026-12-20`) -> propose `Later`.
   - Open issues missing `Target Release`: `#18, #32, #35, #36, #37, #44, #71, #72, #96` -> propose `Later`.
   - **`Target Release` dropdown options missing:** `v0.1.0-beta.3`, `v0.1.0-beta.4`, `v0.1.0-beta.5`, and `v0.1.0` (only `alpha.1/2/5`, `beta.1/2`, `Later` exist). Add `v0.1.0` only after maintainer approves release cut.
5. **Missing `Area` (`5`):** `#71, #72 -> Native Engine`; `#96 -> Memory Planner`; closed `#81, #94 -> Rust Control Plane`.
6. **Missing `Hardware Required` (`13`):** `#49, #50, #54, #59, #60, #94 -> None (CPU only)`; `#51, #52, #53, #55, #96 -> NVIDIA GPU`; `#61 -> NVIDIA GPU ≥ 8 GB`; closed `#81 -> Windows`.
7. **Milestone drift (repo-side, advisory only):** `Z10-A — Architecture Audit & Research` still holds `8` open issues (`#29, #33–#36, #38, #39, #72`); `Z7.7` still holds `#45, #69, #96`; `Z8` holds `14` open issues.

---

## 3. Proposed Update Plan Summary (`61` Deterministic Changes — Zero `Done` Promotions)

Exact item IDs, field IDs, and option IDs live in [`z10f-project2-reconciliation.json`](z10f-project2-reconciliation.json).

| Field | Updates | Key Issues |
| --- | ---: | --- |
| `Status` | `23` | `Inbox`/`Ready`/`Backlog` -> `Testing` (`#29, #30, #33, #34, #37, #38, #39, #45, #51, #53, #54, #61, #69, #96`), `In Review` (`#18, #41, #49, #60`), `In Progress` (`#59`), `Backlog` (`#32, #35, #36, #44`) |
| `Target Release` | `13` | Move stale `v0.1.0-beta.1` (`#26, #27, #28, #52`) + unset open (`#18, #32, #35, #36, #37, #44, #71, #72, #96`) -> `Later` |
| `Hardware Required` | `13` | Backfill `#49–#55, #59–#61, #81, #94, #96` |
| `Priority` | `7` | Open `#49, #50, #72 -> P3`, `#96 -> P2`; closed `#67 -> P3`, `#81 -> P2`, `#94 -> P3` |
| `Area` | `5` | Open `#71, #72 -> Native Engine`, `#96 -> Memory Planner`; closed `#81, #94 -> Rust Control Plane` |
| **Total** | **`61`** | **Every open issue remains open (`0` proposed `Done` transitions)** |

---

## 4. Built-in Workflows & Views Audit (Anti-Drift Recommendations)

| Built-in Workflow | Enabled | Coverage / Gap |
| --- | :---: | --- |
| `Auto-add to project` | `YES` | Prevents missing new issues/PRs (only pre-workflow `PR #2` missed). |
| `Auto-add sub-issues to project` | `YES` | Covers linked sub-issues. |
| `Item added to project` | `YES` | Routes new items into `Inbox` (does NOT populate custom fields). |
| `Item closed` | `YES` | Auto-sets closed issues **and closed-unmerged PRs** (`#3–#12, #80`) to `Done`. |
| `Item reopened` | `YES` | Moves reopened items off `Done`. |
| `Pull request linked to issue` | `YES` | Good baseline linkage. |
| `Pull request merged` | `YES` | Marks merged PRs `Done`. |
| `Auto-close issue` | `NO` | **KEEP DISABLED** so issues are never closed without verified acceptance criteria. |

**Existing Views (`3`):** `Development Board` (`BOARD_LAYOUT`, `-label:dependencies -status:Done`), `Dependencies` (`TABLE_LAYOUT`, `label:dependencies`), `New Features / Roadmap` (`TABLE_LAYOUT`, `-label:dependencies -status:Done`).

**Minimal automation recommendations (owner-approved only; zero remote mutations applied):**
1. Keep built-in `Auto-close issue` disabled.
2. Add one lightweight board view `Blocked / HW-Gated` filtering `label:status:blocked OR label:hardware-verification-needed` (makes `#28, #31, #42, #43, #71` visible at a glance without bloating `Development Board`).
3. Add a scheduled read-only label-vs-board drift check (reusing `tools/github/` conventions) or a tiny `gh project item-edit` script gated behind `--dry-run` (default) once the maintainer approves applying `z10f-project2-reconciliation.json`.
4. Add `v0.1.0` to `Target Release` only when the maintainer authorizes `v0.1.0` release planning; optionally add `PR #2` (`Status=Done`) and filter closed-unmerged PRs out of release-notes queries (`is:merged`).
