# Z10-Final — GitHub Project #2 Reconciliation (`Zwaan Development`)

- **Target board:** [`zwaan-labs` Project #2 — `Zwaan Development`](https://github.com/orgs/zwaan-labs/projects/2) (`PVT_kwDOFhLmYs4BwSTb`, public, open)
- **Evaluated repo tree:** `f953b45ad4bf5604691e26c5f5ac10f6e90c2766` (cross-checked against [`z10f-issue-evidence-matrix.json`](z10f-issue-evidence-matrix.json) & [`../architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) [`159` archs: top-level **`34` real / `64` synth / `10` partial / `51` unsupported**; `cpu_x86_64=35/64/9/51`, `cuda_sm75=33`, `cuda_sm86=7`])
- **Mode:** **STRICTLY READ-ONLY remotely.** Zero remote project edits, zero issue closures, zero release/tag/ruleset mutations performed.
- **Ready-to-apply update plan:** [`z10f-project2-reconciliation.json`](z10f-project2-reconciliation.json) (`61` deterministic field updates, exact `PVTI_*`/`PVTSSF_*`/option IDs, **`0` `Done` promotions for open issues**).

---

## 1. Board Inventory vs Repository Truth

| Metric | Board (`Project #2`) | Repository (`gh`) | Delta / Finding |
| --- | ---: | ---: | --- |
| **Total cards** | `106` | `107` (`44` issues + `63` PRs) | **`1` missing card:** `PR #2` (`MERGED` `2026-12-18`, predates `Auto-add`) |
| **Issues** | `44` (`35` open, `9` closed) | `44` (`35` open, `9` closed) | **`0` missing, `0` orphans, `0` duplicates** |
| **Pull requests** | `62` (`0` open) | `63` (`0` open, `52` merged, `11` closed-unmerged) | **`11` closed-unmerged PRs (`#3–#12, #80`) marked `Done`** by `Item closed` |
| **Draft cards** | `0` | — | Clean |
| **Status counts** | `Done: 71`, `Backlog: 19`, `Testing: 6`, `Inbox: 5`, `In Review: 3`, `Ready: 1`, `In Progress: 1` | — | **`23` open issues have stale statuses** vs `f953b45` |
| **Closure readiness (`f953b45`)** | `0` open proposed `Done` | `9` `APPROVAL_BLOCKED`, `4` `HARDWARE_BLOCKED`, `22` `UNRESOLVED` | Owner closure candidates: `#60`, `#32`, `#61`, `#39` (zero auto-closures) |

---

## 2. Proposed Deterministic Update Plan (`61` Changes — Zero `Done` Promotions)

Exact item IDs, field IDs, and option IDs live in [`z10f-project2-reconciliation.json`](z10f-project2-reconciliation.json) (reason strings refreshed to Wave A/B/C1 evidence at `f953b45`).

| Field | Updates | Key Changes Synced to `f953b45` |
| --- | ---: | --- |
| `Status` | `23` | `In Review` (`#18, #32, #41, #49, #60, #61`), `In Progress` (`#59`), `Testing` (`#29, #30, #33, #34, #37, #38, #39, #45, #51, #53, #54, #69, #96`), `Backlog` (`#35, #36, #44`) |
| `Target Release` | `13` | Move stale `v0.1.0-beta.1` (`#26, #27, #28, #52`) + unset open (`#18, #32, #35, #36, #37, #44, #71, #72, #96`) -> `Later` |
| `Hardware Required` | `13` | Backfill `#49–#55, #59–#61, #81, #94, #96` |
| `Priority` | `7` | Open `#49, #50, #72 -> P3`, `#96 -> P2`; closed `#67 -> P3`, `#81 -> P2`, `#94 -> P3` |
| `Area` | `5` | Open `#71, #72 -> Native Engine`, `#96 -> Memory Planner`; closed `#81, #94 -> Rust Control Plane` |
| **Total** | **`61`** | **Every open issue stays open (`0` proposed `Done` transitions)** |

---

## 3. Additional Drift & Anti-Drift Automation Findings

- **Missing `Target Release` options:** `v0.1.0-beta.3`, `v0.1.0-beta.4`, `v0.1.0-beta.5`, and `v0.1.0` (add `v0.1.0` only after maintainer approves release planning).
- **Milestone drift (advisory):** `Z10-A` still holds `8` open (`#29, #33–#36, #38, #39, #72`), `Z7.7` holds `3` (`#45, #69, #96`), `Z8` holds `14`.
- **Built-in workflows (`7/8` enabled; `Auto-close issue` disabled — KEEP disabled):** Prevent missing new items and mark closed/merged items `Done`, but **cannot** populate custom fields or distinguish closed-unmerged PRs (`#3–#12, #80`) from merged PRs.
- **Views (`3`):** `Development Board`, `Dependencies`, `New Features / Roadmap`. Recommend adding one `Blocked / HW-Gated` view (`label:status:blocked OR label:hardware-verification-needed`) and an optional `--dry-run`-default drift checker (owner-approved only).
