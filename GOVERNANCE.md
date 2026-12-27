# Governance

Zwaan Inference is an open-source project hosted under the [Zwaan Labs](https://github.com/zwaan-labs) GitHub organization.

## Current Structure

The project is currently maintained by its founder and primary maintainer:

- **Lead Maintainer:** Muhammed Emin Çelik (`@Zwannfrederick`)

We intentionally avoid inventing formal steering committees before the contributor base requires them. Governance scales with actual active maintainers.

## Decision-Making Process

- **Routine fixes, tests, and documentation:** Reviewed directly via Pull Request against CI checks (`ci-gate`).
- **Architectural, C99 ABI, or dependency changes:** Proposed through an Architecture RFC issue using [`docs/rfc/0000-template.md`](docs/rfc/0000-template.md) before implementation.
- **Performance and correctness standards:** Claims require reproducible evidence and differential verification (see [Benchmark Methodology](docs/benchmarks/methodology.md)).
- **Equal review standards & maintainer review rights:** Human-written, AI-assisted, and AI-generated PRs are evaluated under identical technical and verification criteria without automated AI detectors; maintainers may request changes or close unverified, unexplained, or non-compliant PRs per [AI_POLICY.md](AI_POLICY.md).

## Release Authorization Policy

Release tag rulesets follow least-privilege separation so published versions remain immutable while authorized release cuts stay auditable:

- **`protect-release-tags-immutable` (`refs/tags/v*`):** Enforces `deletion`, `update`, and `non_fast_forward` with **zero bypass actors** (`bypass_actors: []`). No human or workflow may rewrite or delete a published release tag.
- **`protect-release-tags-creation` (`refs/tags/v*`):** Enforces `creation` with narrowly scoped bypass restricted strictly to explicit release authorization (currently Lead Maintainer role during single-maintainer operation). Automated agents and CI workflows must never create `v*` tags, publish releases, or widen bypass rules without explicit human approval per [`AGENTS.md`](AGENTS.md).
- **Config drift note (`v0.1.0-beta.3` audit):** Live GitHub ruleset `29885886` (`protect-release-tags`) currently combines `creation`, `update`, `deletion`, and `non_fast_forward` under one `always` admin bypass. The proposed split is staged in [`tools/github/config/rulesets.json`](tools/github/config/rulesets.json) (and moderation defaults in [`tools/github/config/moderation.json`](tools/github/config/moderation.json)) for explicit maintainer approval; live rulesets and moderation settings are not modified automatically.

## Growing the Maintainer Team

Contributors who demonstrate sustained, high-quality technical contributions, constructive code reviews, and alignment with the project's correctness-first standards may be invited to **Triage** or **Maintainer** roles by the Lead Maintainer. Responsibilities and permissions will be documented in this file as roles are added.
