# Visibility Drafts — GitHub, PyPI & Docs-Site Metadata (Z10-B.7 Items #23–#25)

> **DRAFT ONLY — DO NOT APPLY OR PUBLISH** without explicit maintainer approval (`D-08`). `pyproject.toml` was intentionally left untouched.

---

## 1. GitHub Repository Description, Topics & Discoverability (#23)

- **Proposed repository description (<=160 chars):**
  `Hardware-adaptive native LLM inference engine in Rust, C++ & CUDA. Zero libllama GGUF runtime, heterogeneous low-VRAM MoE/KV planning, Apache-2.0.` *(146 chars)*
- **Proposed GitHub topics (max 20):**
  `llm`, `llm-inference`, `inference-engine`, `gguf`, `ggml`, `rust`, `cpp`, `cuda`, `moe`, `low-vram`, `quantization`, `kv-cache`, `heterogeneous-computing`, `local-llm`, `openai-compatible`, `memory-management`, `apache-2-0`
- **Social preview / discoverability checklist:**
  - Verify `assets/branding/benchmark-overview.svg` reflects Stage 4 canonical numbers (`docs/measurements/z10b-validation/b6-integrated-final-report.md` — keep hardware S1→S4 deltas separate from Z10-B software deltas!).
  - Pin Discussion `#62` (Architecture & Compatibility Expansion) and a fresh Hardware Reports callout (`#42`, `#69`, `#71`, `#96`).
  - Keep honest badge/copy wording: say *"Zero `libllama`"* and *"Interim `pr33386` CPU patch (`D-04`)"* — **never** *"zero GGML patches"* while active.
  - Do **not** advertise synthetic multi-GPU (`zwaan_mgpu_*`) or distributed simulations as physical multi-GPU support.

---

## 2. PyPI Package Metadata Draft (#24)

Read-only review of `pyproject.toml` (`version = "0.1.0b5"`, `dependencies = []`, `Apache-2.0`, `requires-python = ">=3.10"`):

- **Current strengths:** Accurate zero-dep claim, `license = "Apache-2.0"`, `license-files = ["LICENSE", "THIRD_PARTY_LICENSES.txt"]`, 16 clean keywords, Python `3.10–3.14` classifiers.
- **Suggested edits for next maintainer-approved release PR (`pyproject.toml` untouched now):**
  1. Add `"NOTICE"` to `license-files` (`["LICENSE", "THIRD_PARTY_LICENSES.txt", "NOTICE"]`) to match `MANIFEST.in` from `Z10-B.5`.
  2. Add `[project.urls]` (`Homepage`, `Documentation`, `Repository`, `Issues`, `Changelog`, `Security`) so PyPI sidebar links resolve cleanly.
  3. Update `docs/packaging/pypi-readme.md` (not owned here — flag for B.8 release cut) to mention Z8 9 real-model families, `ZWAAN_KV_CACHE_TYPE=f16` default (`Q4_0` KV experimental), interim `pr33386` CPU patch (`D-04`), and `D-11` sequence-aware safety caveat.
  4. Keep `version` untouched until explicit maintainer release approval (`D-08`, `D-09`).

---

## 3. Documentation Website Structure & Search Discoverability (#25)

Static docs-site navigation skeleton (works cleanly with MkDocs Material, Starlight, or plain GitHub browsing — zero new dependency added):

```text
docs/
├── index (from README.md / README_TR.md)
├── Getting Started
│   ├── Quickstart (docs/getting-started/quickstart.md)
│   ├── Installation: Linux / Source / Windows / macOS (docs/installation/*)
│   └── Troubleshooting & Diagnostics (docs/guides/config-and-troubleshooting.md)
├── Guides & References
│   ├── CLI, Python SDK, C99 ABI & HTTP Serving (docs/guides/cli-python-http-reference.md)
│   ├── Configuration Reference (docs/guides/config-and-troubleshooting.md)
│   └── Architecture, Adaptive Control & D-10/D-11 (docs/guides/architecture-and-adaptive-control.md)
├── Compatibility & Limits
│   ├── Architecture, Format, Quant & HW Matrices (docs/guides/matrices-and-limitations.md)
│   ├── Z8 Capability Matrix & Format Contract (docs/architecture/z8-*.md)
│   └── Known Limitations & NOT_TESTED Register (docs/guides/matrices-and-limitations.md)
├── Benchmarks & Validation
│   ├── nootxlm Matched Protocol + D-11 Exp A–D (docs/benchmarks/nootxlm-matched-comparison-protocol.md)
│   ├── Stage 4 Environment Isolation & Results (docs/measurements/z10b-baseline/, z10b-validation/)
│   └── Reproducibility & Verification Guide (docs/guides/benchmarks-security-and-contributing.md)
├── Security, Governance & Releases
│   ├── Security Policy & B.5 Provenance (SECURITY.md, docs/security/*)
│   ├── Accessibility, Support & Community (ACCESSIBILITY.md, SUPPORT.md, docs/community/*)
│   ├── Migration & Changelog (docs/development/migration-from-argus.md, CHANGELOG.md)
│   └── Roadmaps & Release Drafts (docs/plans/z10a-z10b-implementation-roadmap.md, z10b-release-readiness.md, z10f-documentation-audit.md, docs/releases/v0.1.0-draft.md)
```

**SEO / search hygiene rules:** canonical `<title>` / H1 containing exact technical terms (`GGUF`, `Rust`, `C++`, `CUDA`, `zero libllama`, `low VRAM`, `MoE`), alt text on diagrams/SVG charts, internal links pointing to `main` (never `scratch/` paths), and explicit verification labels (`VERIFIED_REAL_MODEL` / `VERIFIED_SYNTHETIC` / `EXPERIMENTAL` / `NOT_TESTED`) visible above the fold.
