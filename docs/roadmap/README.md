# Roadmap

Zwaan Inference currently ships on an iterative pre-release cadence (`v0.1.1-alpha.1` latest), keeping unmodified GGML `1579b02`, frozen C99 ABI v1 (`47` symbols), and explicit opt-in gates for experimental features.

## Core Strategy & Backlog

- [../architecture/v01x-finalization/README.md](../architecture/v01x-finalization/README.md) — Current `v0.1.1-alpha.2` → `v0.1.2` first stable release plan, legacy audit, issue consolidation (`39 -> 15`), and `O1–O15` roadmap
- [release-strategy-v3.md](release-strategy-v3.md) — Versioning, OIDC PyPI publishing, checksums, external hardware validation gates, and provenance checks
- [GitHub Discussion `#62`](https://github.com/zwaan-labs/zwaan-inference/discussions/62) — Compatibility Expansion Waves program tracker (`#59`/`#60`/`#61` closed; `#29` open)
- [post-alpha-backlog.md](post-alpha-backlog.md) — Consolidated post-alpha backlog across Z3–Z10-A milestones, packaging, CLI ergonomics, and permanent legacy retirement
- [../plans/z10a-z10b-implementation-roadmap.md](../plans/z10a-z10b-implementation-roadmap.md) — Z10-A / Z10-B engineering roadmap (`D-01`..`D-11`)
- [../plans/z10b-release-readiness.md](../plans/z10b-release-readiness.md) — Z10-B.8 release-readiness gate checklist
- [../plans/rocm-mi300x-validation-plan.md](../plans/rocm-mi300x-validation-plan.md) — Planned physical AMD MI300X ROCm/HIP validation
- [../plans/cross-engine-research-matrix.md](../plans/cross-engine-research-matrix.md) — Cross-engine research comparison matrix
- [../PERF_RESEARCH_BACKLOG.md](../PERF_RESEARCH_BACKLOG.md) — Open performance research backlog

## Historical Sprint Plans, Audits & Handoffs (`docs/plans/`)

Preserved for engineering provenance:

- **Z10-Final:** [z10f-final-audit.md](../plans/z10f-final-audit.md) · [z10f-documentation-audit.md](../plans/z10f-documentation-audit.md) · [z10f-consolidation-report.md](../plans/z10f-consolidation-report.md) · [z10f-cicd-distribution-report.md](../plans/z10f-cicd-distribution-report.md) · [z10f-pr33386-removal-plan.md](../plans/z10f-pr33386-removal-plan.md) · [z10f-repo-debt-audit.md](../plans/z10f-repo-debt-audit.md) · [z10f-issue-evidence-matrix.md](../plans/z10f-issue-evidence-matrix.md) · [z10f-project2-reconciliation.md](../plans/z10f-project2-reconciliation.md) · [z10f-manual-handoff.md](../plans/z10f-manual-handoff.md)
- **Z5–Z9:** [roadmap-v2.3-v2.5.md](../plans/roadmap-v2.3-v2.5.md) · [z5.2-execution-plan.md](../plans/z5.2-execution-plan.md) · [z7-architecture-contracts.md](../plans/z7-architecture-contracts.md) · [z8-morning-handoff.md](../plans/z8-morning-handoff.md) · [z8-z9-z10a-handoff-notes.md](../plans/z8-z9-z10a-handoff-notes.md) · [z9-final-handoff.md](../plans/z9-final-handoff.md)

## Research & Experimental Tracks

Future or experimental architecture work is tracked separately from committed release milestones:

- [Research & ZAEF](../research/README.md) — ZAEF GLM (opt-in experimental) and QST (`NO-GO`)
- [Release Notes](../releases/README.md) — Completed pre-releases to date
