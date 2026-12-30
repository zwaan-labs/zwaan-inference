# Zwaan Inference Documentation

Central index for Zwaan Inference (`v0.1.1-alpha.1` pre-release). Zwaan combines a Rust control plane, a native zero-`libllama` C++/CUDA execution engine over unmodified GGML `1579b02`, a frozen C99 ABI v1 (`47` core symbols + `57` optional extension symbols), and a stdlib-only Python SDK.

## Start by Role

| Reader | Recommended Path |
| --- | --- |
| **Users installing Zwaan** | [Getting Started](getting-started/README.md) → [Configuration](configuration/README.md) → [Deployment](deployment/README.md) |
| **Performance evaluators** | [Performance & Benchmarks](benchmarks/README.md) → [Matched Protocol](benchmarks/nootxlm-matched-comparison-protocol.md) → [Raw Measurements](measurements/README.md) |
| **C / Rust / Python integrators** | [API Reference](api/README.md) → [`include/README.md`](../include/README.md) → [`zwaan/README.md`](../zwaan/README.md) |
| **Engine & runtime contributors** | [Architecture](architecture/README.md) → [Development & Contributing](development/README.md) → [`engine/README.md`](../engine/README.md) / [`rust/README.md`](../rust/README.md) |
| **Researchers** | [Research & ZAEF](research/README.md) → [ZAEF](research/zaef/README.md) → [Z10-A Decision Ledger](research/z10a/12-research-decision-ledger.md) |

## Documentation Categories

| Category | Entry Page | Scope |
| --- | --- | --- |
| **Getting Started** | [getting-started/README.md](getting-started/README.md) | Installation quickstart, first local run, and troubleshooting |
| **Installation** | [installation/README.md](installation/README.md) | Source builds, Windows ZIPs, macOS experimental tarballs, and wheel packaging |
| **Architecture** | [architecture/README.md](architecture/README.md) | Verified system architecture, Mermaid diagrams, lifecycle, and maturity matrix |
| **Performance & Benchmarks** | [benchmarks/README.md](benchmarks/README.md) | Matched benchmark methodology, current release results, caveats, and historical baselines |
| **Hardware & Model Compatibility** | [hardware/README.md](hardware/README.md) | 5-tier platform matrix and 159-entry registry vs. physically verified models |
| **Configuration** | [configuration/README.md](configuration/README.md) | Config precedence, default-OFF safety rule, and runtime knob groups |
| **API Reference** | [api/README.md](api/README.md) | Core & extension C99 ABIs, OpenAI `/v1/*` gateway, CLI, and Python APIs |
| **Deployment** | [deployment/README.md](deployment/README.md) | Release artifacts, systemd service, Docker recipes, headless bootstrap, and security |
| **Development & Contributing** | [development/README.md](development/README.md) | Testing guides, contributor policies, security audits, and sprint records |
| **Research & ZAEF** | [research/README.md](research/README.md) | ZAEF (GLM opt-in, QST NO-GO), Z10-A audits, GGML defect notes, and empirical verdicts |
| **Release Notes** | [releases/README.md](releases/README.md) | Chronological pre-release notes (`v0.1.0-alpha.1` through `v0.1.1-alpha.1`) |
| **Roadmap** | [roadmap/README.md](roadmap/README.md) | Release strategy, active backlog, and sprint/audit plans |

## Component READMEs

- [`engine/README.md`](../engine/README.md) — Native C++17 execution engine and GGML substrate build
- [`rust/README.md`](../rust/README.md) — `zwaan-core`, `zwaand`, and `zwaan-cli` workspace
- [`zwaan/README.md`](../zwaan/README.md) — Zero-dependency Python SDK (`NativeEngine`, `ZwaanClient`)
- [`include/README.md`](../include/README.md) — Frozen core C99 ABI and optional extension headers
- [`tests/README.md`](../tests/README.md) — Python, C++, C99 ABI, and sanitizer verification suites
- [`scripts/README.md`](../scripts/README.md) — Install, systemd, headless, and analysis scripts

## Additional Collections

- **Raw Measurement Ledgers:** [`measurements/README.md`](measurements/README.md) — Immutable machine-generated JSON/JSONL/report evidence
- **Reference Backend Integration:** [`integrations/llama.cpp/README.md`](../integrations/llama.cpp/README.md) — Pinned `llama.cpp` transition/oracle adapter
- **Consolidated Z10-B Guides:** [Architecture & Adaptive Control](guides/architecture-and-adaptive-control.md) · [CLI/Python/ABI/HTTP Reference](guides/cli-python-http-reference.md) · [Config & Troubleshooting](guides/config-and-troubleshooting.md) · [Matrices & Limitations](guides/matrices-and-limitations.md) · [Benchmarks, Security & Contributing](guides/benchmarks-security-and-contributing.md)
- **Community & Governance:** [Hardware Validation Program](community/hardware-validation-program.md) · [Rust Contributor Tasks](community/rust-contributor-tasks.md) · [Moderation Checklist](community/moderation-and-community-checklist.md) · [Outreach Tracker](community/outreach-tracker.md) · [RFC Template](rfc/0000-template.md)
- **Security & Provenance:** [Z10-B Security & Provenance](security/b5-security-provenance-report.md) · [Z10-F Security & Licensing Audit](security/z10f-security-licensing-audit.md) · [Legacy Retirement Audit](security/g5-legacy-retirement-audit.md) · [Counsel Checklist](security/counsel-checklist.md)
- **Project Root Policies:** [`README.md`](../README.md) · [`README_TR.md`](../README_TR.md) · [`CONTRIBUTING.md`](../CONTRIBUTING.md) · [`GOVERNANCE.md`](../GOVERNANCE.md) · [`SECURITY.md`](../SECURITY.md) · [`SUPPORT.md`](../SUPPORT.md) · [`AI_POLICY.md`](../AI_POLICY.md) · [`ACCESSIBILITY.md`](../ACCESSIBILITY.md) · [`CODE_OF_CONDUCT.md`](../CODE_OF_CONDUCT.md) · [`CHANGELOG.md`](../CHANGELOG.md)
