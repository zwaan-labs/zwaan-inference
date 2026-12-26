# Z10-B.7 Deliverables Index (28/28 Mapped) & Unowned Patch-Wording Queue

> **Branch:** `sprint/z10b-docs` (source of truth: `sprint/z10b-integrated` @ `61c1824`).  
> **Status:** Complete with verified B.6 numbers (`sprint/z10b-integrated @ 61c1824`, `b6-integrated-final-report.md` @ `152dfe01`); B.7 verified **`[PASS]`** and B.8 Gate 16 **`CONDITIONAL GO`** per independent verifier `#66`.

## 1. All 28 Mandatory Z10-B.7 Deliverables

| # | Deliverable | Primary File(s) (Owned) | Status |
| ---: | --- | --- | --- |
| 1 | Complete `README` modernization | `README.md`, `README_TR.md` | `COMPLETE` |
| 2 | Accurate architecture diagrams | `README.md`, `README_TR.md`, `docs/guides/architecture-and-adaptive-control.md` | `DRAFT_COMPLETE` |
| 3 | Installation & quickstart guides | `docs/guides/cli-python-http-reference.md §1` (+ links `docs/installation/*`, `docs/getting-started/quickstart.md`) | `DRAFT_COMPLETE` |
| 4 | CLI reference | `docs/guides/cli-python-http-reference.md §2` | `DRAFT_COMPLETE` |
| 5 | Python API reference | `docs/guides/cli-python-http-reference.md §3` | `DRAFT_COMPLETE` |
| 6 | Native C ABI reference | `docs/guides/cli-python-http-reference.md §4` (+ links `docs/api/c-abi.md`) | `DRAFT_COMPLETE` |
| 7 | HTTP/OpenAI-compatible serving docs | `docs/guides/cli-python-http-reference.md §5` (+ links `docs/openai-compatibility.md`) | `DRAFT_COMPLETE` |
| 8 | Supported model architecture matrix | `docs/guides/matrices-and-limitations.md §1` (+ links `docs/architecture/z8-capability-matrix.md`) | `DRAFT_COMPLETE` |
| 9 | Supported format & quantization matrix | `docs/guides/matrices-and-limitations.md §2`, `docs/architecture/z8-format-quant-contract.md` | `DRAFT_COMPLETE` |
| 10 | Hardware/backend compatibility matrix | `docs/guides/matrices-and-limitations.md §3`, `README.md`, `README_TR.md` | `DRAFT_COMPLETE` |
| 11 | Single-GPU, multi-GPU & distributed guides | `docs/guides/architecture-and-adaptive-control.md §4` | `DRAFT_COMPLETE` |
| 12 | Adaptive planner & kernel dispatch docs | `docs/guides/architecture-and-adaptive-control.md §§2–3` | `DRAFT_COMPLETE` |
| 13 | Configuration reference | `docs/guides/config-and-troubleshooting.md §1` | `DRAFT_COMPLETE` |
| 14 | Troubleshooting & diagnostics | `docs/guides/config-and-troubleshooting.md §2` | `DRAFT_COMPLETE` |
| 15 | Benchmark methodology & reproducibility | `docs/guides/benchmarks-security-and-contributing.md §1` (+ links `docs/benchmarks/nootxlm-matched-comparison-protocol.md`) | `DRAFT_COMPLETE` |
| 16 | Verified benchmark results | `docs/guides/benchmarks-security-and-contributing.md §2` | `COMPLETE` |
| 17 | Security & resource safety docs | `docs/guides/benchmarks-security-and-contributing.md §3` (+ links `SECURITY.md`, `docs/security/*`) | `DRAFT_COMPLETE` |
| 18 | Known limitations & `NOT_TESTED` matrix | `docs/guides/matrices-and-limitations.md §4` | `DRAFT_COMPLETE` |
| 19 | Developer & contributor guides | `docs/guides/benchmarks-security-and-contributing.md §4` (+ links `CONTRIBUTING.md`, `AI_POLICY.md`, `AGENTS.md`) | `DRAFT_COMPLETE` |
| 20 | License, attribution & provenance docs | `docs/guides/benchmarks-security-and-contributing.md §3` (+ links `LICENSE`, `NOTICE`, `REUSE.toml`, `docs/security/*`) | `DRAFT_COMPLETE` |
| 21 | Migration guide & changelog | `docs/guides/benchmarks-security-and-contributing.md §4`, `docs/plans/z10b-release-readiness.md` | `DRAFT_COMPLETE` |
| 22 | Roadmap synchronization | `docs/plans/z10a-z10b-implementation-roadmap.md` | `DRAFT_COMPLETE` |
| 23 | GitHub repo description, topics & discoverability | `docs/visibility-drafts/metadata-and-site.md §1` | `DRAFT_ONLY` (`USER_APPROVAL_GATED`) |
| 24 | PyPI metadata & package docs | `docs/visibility-drafts/metadata-and-site.md §2` | `DRAFT_ONLY` (`USER_APPROVAL_GATED`) |
| 25 | Docs website structure & SEO | `docs/visibility-drafts/metadata-and-site.md §3` | `DRAFT_ONLY` |
| 26 | GitHub Discussions & community drafts | `docs/visibility-drafts/community-announcements.md §2` | `DRAFT_ONLY` (`USER_APPROVAL_GATED`) |
| 27 | HF, HN, Reddit, DEV & LinkedIn drafts | `docs/visibility-drafts/community-announcements.md §3` | `DRAFT_ONLY` (`USER_APPROVAL_GATED`) |
| 28 | Accurate competitive positioning | `docs/visibility-drafts/community-announcements.md §1`, `README.md`, `README_TR.md` | `DRAFT_COMPLETE` |
| **B.8** | 16-gate RC readiness matrix & runbook | `docs/plans/z10b-release-readiness.md` | `COMPLETE` (Gate 16 **`CONDITIONAL GO`** per verifier `#66`) |

## 2. `"zero GGML patches"` Audit — Fixed (Owned) vs Remaining (Unowned / Historical)

**Fixed on `sprint/z10b-docs` (owned `docs/architecture/`):**
- `docs/architecture/compatibility-expansion-policy.md:14`
- `docs/architecture/z8-format-quant-contract.md:4`
- `docs/architecture/z9-execution-and-distributed.md:22`

**Left untouched (outside owned paths / historical records — flagged for coordinator/maintainer decision):**
- `docs/plans/z7-architecture-contracts.md:5,357,379` *(incl. verifier `#15` nit on `:5`)*
- `docs/development/z6-sprint-summary.md:27`
- `docs/development/z7-sprint-summary.md:36`
- `docs/plans/z9-final-handoff.md:152`
- `docs/releases/v0.1.0-beta.5.md:10` *(frozen release note — historical)*
- `docs/roadmap/post-alpha-backlog.md:16` *(historical Z7 row)*
