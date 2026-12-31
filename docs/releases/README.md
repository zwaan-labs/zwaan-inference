# Release Notes

Chronological index of Zwaan Inference pre-release notes. Historical release records in this directory are kept unmodified. For the consolidated changelog, see [`CHANGELOG.md`](../../CHANGELOG.md).

## Current Stable Release (`v0.1.2`)

`v0.1.2` is the first stable release (superseding `v0.1.0-alpha.2` as GitHub `/releases/latest`; `v0.1.1-alpha.2` was intentionally skipped). All historical tags and pre-release records remain preserved unmodified.

| Release | Date / Status | Summary |
| --- | --- | --- |
| [v0.1.2.md](v0.1.2.md) | 2026-12-31 (Stable, Latest) | Decode recovery, policy snapshot hot-path fix, zero-patch GGML `1579b02` fusions, ROCm nightly Bash fix, hybrid GPU fixture fix, verified T4 gates (`overlap` default-OFF) |
| [v0.1.1-alpha.1.md](v0.1.1-alpha.1.md) | 2026-12-30 (Pre-release) | Opt-in default-OFF experimental GLM Tier-B/C elastic memory on unmodified GGML `1579b02`; QST excluded (`NO-GO`) |

## `v0.1.0` Pre-Release Series

| Release | Summary |
| --- | --- |
| [v0.1.0-beta.6.md](v0.1.0-beta.6.md) | Zero-patch GGML `1579b02` (`pr33386` removed), 159-arch registry, `57`-symbol optional extension ABI, default-OFF speculative framework |
| [v0.1.0-beta.5.md](v0.1.0-beta.5.md) | Z6 persistent CPU thread pool, `ExpertCache`, SWA ring KV, adaptive placement *(historical: shipped `pr33386`)* |
| [v0.1.0-beta.4.md](v0.1.0-beta.4.md) | Z5 adaptive execution planner, E1 D2D recurrent backups, `#68` native `f16` KV default |
| [v0.1.0-beta.3.md](v0.1.0-beta.3.md) | Experimental macOS `arm64`/`x86_64` CPU & Metal compile foundation, three-platform release automation |
| [v0.1.0-beta.2.md](v0.1.0-beta.2.md) | Native Windows `x86_64` CPU/CUDA 12.8 portable ZIPs and CI |
| [v0.1.0-beta.1.md](v0.1.0-beta.1.md) | Multi-architecture native graphs, hybrid recurrent state, heterogeneous PagedKV, opt-in MoE streaming |
| [v0.1.0-alpha.5.md](v0.1.0-alpha.5.md) | Z3 continuous batching and adaptive scheduler (`47` C ABI v1 symbols) |
| [v0.1.0-alpha.4.md](v0.1.0-alpha.4.md) | Z2 opt-in paged KV cache, prefix sharing, and heterogeneous memory |
| [v0.1.0-alpha.3.md](v0.1.0-alpha.3.md) | Native sampling and multi-sequence execution |
| [v0.1.0-alpha.2.md](v0.1.0-alpha.2.md) | Early native execution iteration (`PyPI 0.1.0a2`) |
| [v0.1.0-alpha.1.md](v0.1.0-alpha.1.md) | Initial Zwaan Inference alpha release notes |

## Drafts & Historical Checklists (Not Published Releases)

- [v0.1.0-draft.md](v0.1.0-draft.md) — Unpublished `v0.1.0` stable release notes draft
- [v0.1.0-beta.1-readiness.md](v0.1.0-beta.1-readiness.md) — Historical Z4 closure / `v0.1.0-beta.1` readiness checklist

## Related Documents

- [Roadmap & Release Strategy](../roadmap/release-strategy-v3.md) — Versioning continuity (`ARGUS 2.6.0` → `Zwaan 0.1.x`), OIDC publishing, and external hardware gates
- [CHANGELOG.md](../../CHANGELOG.md) — Full repository changelog
