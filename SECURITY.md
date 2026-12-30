# Security Policy

## Supported Versions

Security fixes are applied to the active `0.1.1` pre-release line (currently `0.1.1-alpha.1` / PyPI `0.1.1a1`) and the latest tagged release on `main` (prior baseline: `0.1.0-beta.6` / PyPI `0.1.0b6`). Legacy ARGUS `v0.5.0`–`v2.6.0` tags are archived and unsupported.

| Version | Supported |
| --- | --- |
| `0.1.1-alpha.1` (PyPI `0.1.1a1`) / `main` | Yes |
| `0.1.0-beta.6` (PyPI `0.1.0b6`) | Security backports (upgrade recommended) |
| Earlier `v0.1.0-*` pre-releases | Best-effort (upgrade recommended) |
| Legacy ARGUS `v0.5.0`–`v2.6.0` | No (archived) |

## Reporting a Vulnerability

**Do not open a public GitHub issue or pull request for security vulnerabilities.**

- **Preferred channel (once enabled):** GitHub Private Vulnerability Reporting under the repository **Security -> Advisories** tab *(note: pending activation by repository admin during repository setup)*.
- **Direct private contact:** Email `memineminm120@gmail.com` with subject `[SECURITY] zwaan-inference: <short summary>`.

Include:
- Affected component (e.g., GGUF parser, C99 ABI, `zwaand` HTTP gateway, CI workflow)
- Commit SHA or release tag
- Minimal reproduction steps or malformed input fixture
- Impact assessment

## Security Boundaries & Scope

Areas considered security-relevant:
- Memory safety, integer overflows, or out-of-bounds reads when parsing untrusted model files (`engine/src/zwaan_gguf_{loader,shards,kv,digest}.cpp`, `engine/src/zwaan_safetensors_loader.cpp`, `rust/crates/zwaan-core/src/gguf_reader.rs`)
- Remote bind authentication bypass, SSRF, body-limit bypass, or path traversal in `zwaand` (`rust/crates/zwaand/src/{auth,body_limit}.rs`)
- Command injection or privilege escalation in scripts and GitHub Actions workflows

## Disclosure Expectations

- Initial acknowledgement target: within 72 hours (best-effort, single maintainer).
- Coordinated disclosure after a fix is verified and published.

## Supply-Chain & Artifact Verification

- Release artifacts include SHA-256 manifests (`SHA256SUMS` / `.sha256` sidecars) and `BUILD_PROVENANCE.json` (Windows ZIPs and macOS tarballs); PyPI packages use OIDC Trusted Publishing with PEP 740 attestations.
- Reproducible SBOM generation (CycloneDX 1.5 / SPDX 2.3): `python3 tools/packaging/generate_sbom.py --format both --out-dir <dir>`
- Provenance, REUSE/SPDX metadata, `MANIFEST.in`, secret, and telemetry hygiene check: `python3 tools/packaging/verify_provenance.py`
- Rust dependency license, advisory, ban, and source policy: `deny.toml` (mirrored with `rust/deny.toml`).
