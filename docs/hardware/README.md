# Hardware & Model Compatibility

Canonical entry point for Zwaan Inference platform verification tiers and model architecture coverage.

## Platform Verification Tiers

Zwaan classifies every platform/backend into five mutually exclusive tiers:

1. **Physically Verified:** Executed on real silicon with recorded outputs and known release scope.
2. **Hosted CI:** Verified automatically on GitHub-hosted CPU runners only (no physical hardware sign-off).
3. **Compile-Only:** Builds cleanly in CI/Docker with zero physical runtime execution.
4. **Experimental:** Usable for evaluation behind explicit warnings, opt-in flags, or unsigned packaging.
5. **Unsupported:** No prebuilt native binaries, no hardware access, or rejected by engineering gates.

See [compatibility.md](compatibility.md) for the full 5-tier table, driver/memory notes, and PCI bus deduplication rules.

## Architecture Registry vs. Physically Verified Models

Do **not** conflate the 159-entry canonical architecture registry with physically verified real model checkpoints:

- **Registry (`docs/architecture/compatibility-registry.json`, rev `2026-12-28`):** **`159` entries** (`33` reusable primitives, `44` `ggml_type` enums from GGML `1579b02`):
  - `45` `VERIFIED_REAL_MODEL`
  - `112` `VERIFIED_SYNTHETIC` (graph/contract tests only, not real weight runs)
  - `2` `PARTIAL` (`gemma4-moe`, `plamo2`)
  - `0` `UNSUPPORTED` overall
- **Physically recorded checkpoints (`tested_checkpoints`):** **`56` records** across:
  - `cpu_x86_64`: `45` `VERIFIED_REAL_MODEL`, `2` `PARTIAL`, `112` `VERIFIED_SYNTHETIC`
  - `cuda_sm75` (Tesla T4): `43` `VERIFIED_REAL_MODEL`, `1` `PARTIAL`, `1` `UNSUPPORTED`, `114` `IMPLEMENTED_UNVERIFIED`
  - `cuda_sm86` (RTX 3050 Ti): `7` `VERIFIED_REAL_MODEL`, `2` `PARTIAL`, `12` `VERIFIED_SYNTHETIC`, `137` `IMPLEMENTED_UNVERIFIED`, `1` `UNSUPPORTED`
  - `metal`, `rocm`, `vulkan`: `158` `HARDWARE_BLOCKED`, `1` `UNSUPPORTED`

## Documents & Matrices

- [compatibility.md](compatibility.md) — 5-tier platform matrix, backend notes, and anonymized hardware reporting
- [`../architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) — Machine-validated canonical architecture registry
- [`../architecture/compatibility-expansion-policy.md`](../architecture/compatibility-expansion-policy.md) — Admission and promotion rules for new architectures
- [`../guides/matrices-and-limitations.md`](../guides/matrices-and-limitations.md) — Generated full compatibility table and `NOT_TESTED` / `HARDWARE_BLOCKED` register
- [`../architecture/z8-capability-matrix.md`](../architecture/z8-capability-matrix.md) — Current capability matrix (`z4-architecture-matrix.md` is a **historical `v2.3` Z4.3b snapshot** from `2026-12-20`)
- [`../architecture/windows-compatibility-matrix.md`](../architecture/windows-compatibility-matrix.md) *(historical `v0.1.0-beta.2` Z4.4 snapshot)* & [`../architecture/macos-compatibility-matrix.md`](../architecture/macos-compatibility-matrix.md) — OS-specific matrices
- [`../community/hardware-validation-program.md`](../community/hardware-validation-program.md) — Voluntary community hardware testing protocol
