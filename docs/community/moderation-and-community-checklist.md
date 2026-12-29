# Community Standards Checklist & Staged Moderation Settings

This document consolidates the GitHub Community Standards audit (avoiding duplicate root docs) and stages recommended repository moderation settings for explicit owner approval.

## 1. GitHub Community Standards Checklist

| Standard / Health Item | Canonical File | Status | Notes |
| --- | --- | --- | --- |
| Project description & README | [`README.md`](../../README.md) | `PRESENT` | Links docs, hardware matrices, contributing, license, and acknowledgements. |
| License | [`LICENSE`](../../LICENSE) | `PRESENT` | Apache-2.0 (core engine unrestricted). |
| Third-party attribution & SPDX | [`NOTICE`](../../NOTICE), `REUSE.toml`, `THIRD_PARTY_LICENSES.txt` | `PRESENT` | Checked by `tools/packaging/verify_provenance.py`. |
| Code of Conduct | [`CODE_OF_CONDUCT.md`](../../CODE_OF_CONDUCT.md) | `PRESENT` | Contributor Covenant v2.1 with private reporting email. |
| Contributing guidelines | [`CONTRIBUTING.md`](../../CONTRIBUTING.md) | `PRESENT` | Engineering rules, PR limits, hardware reporting, AI disclosure policy. |
| Security policy | [`SECURITY.md`](../../SECURITY.md) | `PRESENT` | Private vulnerability reporting instructions. |
| Support & maintenance policy | [`SUPPORT.md`](../../SUPPORT.md) | `PRESENT` | Channel map, best-effort expectations, Z-Reset maintenance-mode lifecycle. |
| Governance | [`GOVERNANCE.md`](../../GOVERNANCE.md) | `PRESENT` | Lead maintainer structure, RFC policy, release tag authorization. |
| Accessibility statement | [`ACCESSIBILITY.md`](../../ACCESSIBILITY.md) | `PRESENT` | Accurate CLI/API/doc scope; zero unsupported WCAG/508 compliance claims. |
| AI contribution policy | [`AI_POLICY.md`](../../AI_POLICY.md) | `PRESENT` | Equal verification and accountability standards. |
| Issue forms | `.github/ISSUE_TEMPLATE/*.yml` | `PRESENT` | `bug_report`, `feature_request`, `hardware_report`, `benchmark_results`, `performance_regression`, `model_support`, `architecture_rfc`, `documentation`, `config` (`blank_issues_enabled: false`). |
| Discussion templates | `.github/DISCUSSION_TEMPLATE/*.yml` | `PRESENT` | 5 structured categories (`hardware-reports`, `performance-research`, `architecture-rfcs`, `contributor-coordination`, `experimental-features`). |
| Pull Request template | [`.github/PULL_REQUEST_TEMPLATE.md`](../../.github/PULL_REQUEST_TEMPLATE.md) | `PRESENT` | Verification, ABI/linkage, and disclosure checklist. |
| Code owners | [`.github/CODEOWNERS`](../../.github/CODEOWNERS) | `PRESENT` | Decoupled from automated `pr-policy` maintainer exemptions. |
| Community Hardware Validation Program | [`docs/community/hardware-validation-program.md`](hardware-validation-program.md) | `PRESENT` | Voluntary, opt-in, zero-telemetry reporting guide. |
| Telemetry check | `tools/packaging/verify_provenance.py` | `VERIFIED` | `7/7` checks pass (`1000` files checked at `e5c3b3f`); `secrets_and_telemetry` enforces zero hidden/mandatory telemetry SDKs. |

*Zero-duplication audit:* Existing `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `GOVERNANCE.md`, `SECURITY.md`, `SUPPORT.md`, `AI_POLICY.md`, and `docs/benchmarks/nootxlm-matched-comparison-protocol.md` were extended in-place or linked directly rather than duplicated. `MAINTAINERS.md` was intentionally omitted because [`GOVERNANCE.md`](../../GOVERNANCE.md) already lists the single Lead Maintainer.

## 2. Repository Moderation Settings (Staged — Owner Approval Required)

Live GitHub repository moderation settings are **never modified automatically**. Proposed defaults are staged in [`tools/github/config/moderation.json`](../../tools/github/config/moderation.json) (alongside branch/tag rulesets in [`tools/github/config/rulesets.json`](../../tools/github/config/rulesets.json)) for explicit owner review in GitHub Web UI:

1. **Fork PR workflow approval:** Enable *Require approval for all outside collaborators* under *Settings -> Actions -> General*. This complements per-owner concurrency scoping in `.github/workflows/pr-policy.yml` by mitigating shared `app_id: 15368` check-name spoofing (`#18`).
2. **Interaction limits:** Keep disabled (`none`) during normal operation; use time-bounded presets (`existing_users` 24 h or `contributors_only` 7 d) only during active spam/harassment spikes.
3. **Comment minimization:** Minimize spam/abuse/off-topic comments with an explicit reason instead of deleting, while preserving good-faith technical critiques and negative benchmark results.
4. **Secret / PII hygiene:** Promptly edit/redact accidentally posted tokens or private paths in issues/discussions and remind reporters to rotate exposed credentials.
5. **Non-destructive PR policy:** Never enable auto-closing bots for concurrent PR limits (`pr-policy.yml` only labels and comments).
