# Support

## Before Opening a Thread

1. Check the [Quickstart Guide](docs/getting-started/quickstart.md) and [Troubleshooting](docs/getting-started/troubleshooting.md).
2. Review the [Hardware Compatibility Matrix](docs/hardware/compatibility.md) and [Migration from ARGUS](docs/development/migration-from-argus.md).
3. Search existing [Issues](https://github.com/zwaan-labs/zwaan-inference/issues) and [Discussions](https://github.com/zwaan-labs/zwaan-inference/discussions).

## Where to Ask

| Need | Channel |
| --- | --- |
| Usage questions, build help, configuration tuning | [Discussions — Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a) |
| Community hardware results & device benchmarks | [Discussions — Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) |
| Voluntary reproducible benchmark feedback (zero telemetry) | [Issue Forms — Benchmark Results](https://github.com/zwaan-labs/zwaan-inference/issues/new?template=benchmark_results.yml) · [Program Guide](docs/community/hardware-validation-program.md) |
| Exploratory benchmarks, profiling & optimization studies | [Discussions — Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) |
| Early architectural / C99 ABI design proposals | [Discussions — Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) |
| Active multi-PR planning & hardware testing requests | [Discussions — Contributor Coordination](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/contributor-coordination) |
| Prototypes & experimental inference ideas | [Discussions — Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features) |
| Reproducible bug, crash, or correctness issue | [Issue Forms — Bug Report](https://github.com/zwaan-labs/zwaan-inference/issues/new/choose) |
| Performance regression with measurements | [Issue Forms — Performance Regression](https://github.com/zwaan-labs/zwaan-inference/issues/new/choose) |
| Tracked hardware compatibility defect | [Issue Forms — Hardware Compatibility Issue](https://github.com/zwaan-labs/zwaan-inference/issues/new/choose) |
| Security vulnerability | Follow [SECURITY.md](SECURITY.md) — **never open a public issue** |

## Helpful Diagnostic Output

When requesting help, attach anonymized output from:

```bash
zwaan doctor --json
```

Strip personal paths, tokens, or proprietary prompts before posting. Zwaan sends **no mandatory or hidden telemetry**; all diagnostic commands run strictly locally.

## Support Expectations

Zwaan Inference is currently maintained by a single Lead Maintainer (see [GOVERNANCE.md](GOVERNANCE.md)) on a **best-effort community basis**:

- **No SLA:** Open-source issues and discussions carry no guaranteed response or resolution timeline. Commercial support or SLAs apply only under a separate written agreement.
- **Triage priority order:**
  1. Security vulnerabilities (private disclosure via [SECURITY.md](SECURITY.md) only)
  2. Correctness defects, data corruption, crashes, or resource-safety failures
  3. Measured regressions on verified platforms
  4. Hardware compatibility bugs and reproducible reports ([Community Hardware Validation Program](docs/community/hardware-validation-program.md))
  5. Documentation, accessibility ([ACCESSIBILITY.md](ACCESSIBILITY.md)), and feature requests
- **Actionable reports get faster triage:** Include exact commit/version, anonymized `zwaan doctor --json`, minimal reproduction command, and separated cold/warm measurements where applicable.

## Maintenance-Mode & Release Lifecycle Policy (Z-Reset)

- **Pre-release (`0.1.0-alpha.x` / `0.1.0-beta.x` / `0.1.1-alpha.x`):** Fixes target the latest pre-release branch; older pre-releases do not receive backports. (`v0.1.0-alpha.2` is preserved intentionally as a normal-release historical baseline until `v0.1.2` stable ships.)
- **Z-Reset maintenance-first mode after stable release:** Once a major engineering cycle stabilizes and ships (such as the planned `v0.1.2` stable release, once maintainer-approved), Zwaan enters a **maintenance-first** period focused on bug fixes, security patches, correctness/safety issues, and OS/driver/dependency compatibility rather than speculative rewrites.
- **New major cycles:** Major new engine sprints start only when justified by real user demand, verified hardware opportunities, or meaningful research findings.
- **Deprecations & breaking changes:** Public C99 ABI changes require an explicit RFC and maintainer approval; existing safety floors and fail-closed defaults are preserved.
