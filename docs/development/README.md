# Development & Contributing

Guides for building, testing, auditing, and contributing to Zwaan Inference.

## Build & Test

- [testing.md](testing.md) — Rust workspace, Python packaging/SDK, C++ engine, C99 ABI, and live model tests
- [../installation/building-from-source.md](../installation/building-from-source.md) — CMake native-only and optional reference builds
- [macos-runner-resilience.md](macos-runner-resilience.md) — Handling GitHub-hosted macOS CI runner capacity and timeout behavior
- [migration-from-argus.md](migration-from-argus.md) — Historical migration from ARGUS binaries, config dirs, and env vars
- [`tests/README.md`](../../tests/README.md) — Test suite layout and categories

## Governance, Policies & Community

- [CONTRIBUTING.md](../../CONTRIBUTING.md) — Pull request workflow, validation expectations, and coding standards
- [GOVERNANCE.md](../../GOVERNANCE.md) — Project decision authority and maintainer roles
- [AI_POLICY.md](../../AI_POLICY.md) — Accountability rules for AI-assisted and AI-generated contributions
- [AGENTS.md](../../AGENTS.md) — Coding agent instructions for this repository
- [CODE_OF_CONDUCT.md](../../CODE_OF_CONDUCT.md) · [ACCESSIBILITY.md](../../ACCESSIBILITY.md) · [SUPPORT.md](../../SUPPORT.md) · [SECURITY.md](../../SECURITY.md)
- [Rust Contributor Tasks](../community/rust-contributor-tasks.md) · [Hardware Validation Program](../community/hardware-validation-program.md) · [Moderation Checklist](../community/moderation-and-community-checklist.md) · [Outreach Tracker](../community/outreach-tracker.md)
- [RFC Template](../rfc/0000-template.md) — Proposal format for architectural or ABI changes

## Security, Licensing & Provenance

- [Z10-B Security & Provenance Report](../security/b5-security-provenance-report.md)
- [Z10-F Security & Licensing Audit](../security/z10f-security-licensing-audit.md)
- [Legacy Retirement Audit](../security/g5-legacy-retirement-audit.md)
- [Counsel Checklist](../security/counsel-checklist.md)

## Historical Sprint & Validation Records

These documents are preserved as chronological engineering records:

| Sprint / Milestone | Record |
| --- | --- |
| Sprint 00 / G3-P | [sprint-00-audit.md](sprint-00-audit.md) · [post-g3p-integration.md](post-g3p-integration.md) |
| Namespace Migration | [zwaan-namespace-audit.md](zwaan-namespace-audit.md) |
| Z0–Z2 | [z01-cuda-numerics.md](z01-cuda-numerics.md) · [z02-z03-z1-validation.md](z02-z03-z1-validation.md) · [z2-paged-kv-validation.md](z2-paged-kv-validation.md) |
| Z5 | [z5-checkpoint-2026-12-22.md](z5-checkpoint-2026-12-22.md) · [z5.1-native-only-audit.md](z5.1-native-only-audit.md) · [z5.2-cicd-and-metal-findings.md](z5.2-cicd-and-metal-findings.md) |
| Z6 | [z6.2-expert-residency.md](z6.2-expert-residency.md) · [z6-sprint-summary.md](z6-sprint-summary.md) |
| Z7 / Z7.7 | [z7-sprint-summary.md](z7-sprint-summary.md) · [z77-sprint-summary.md](z77-sprint-summary.md) · [z77-issue-reconciliation.md](z77-issue-reconciliation.md) |
