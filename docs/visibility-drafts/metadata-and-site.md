# Visibility Drafts — GitHub, PyPI & Docs-Site Metadata

> **DRAFT ONLY — DO NOT APPLY OR PUBLISH** without explicit maintainer approval. `pyproject.toml` is not modified by this document.

---

## 1. GitHub Repository Description, Topics & Discoverability

- **Proposed repository description (`<=160` chars):**
  `Hardware-adaptive native LLM inference engine in Rust, C++ & CUDA. Zero libllama GGUF runtime, heterogeneous low-VRAM MoE/KV planning, Apache-2.0.` *(146 chars)*
- **Proposed GitHub topics (max 20):**
  `llm`, `llm-inference`, `inference-engine`, `gguf`, `ggml`, `rust`, `cpp`, `cuda`, `moe`, `low-vram`, `quantization`, `kv-cache`, `heterogeneous-computing`, `local-llm`, `openai-compatible`, `memory-management`, `apache-2-0`
- **Social preview / discoverability checklist:**
  - Keep `assets/branding/benchmark-overview.svg` aligned with verified `Qwen2.5-0.5B-Instruct` vs. `llama.cpp 1579b02` numbers and explicitly scoped to RTX 3050 Ti `4 GB`.
  - Keep wording honest: zero `libllama`, zero `libgomp`, unmodified GGML `1579b02` (`0` patches).
  - Do **not** advertise synthetic multi-GPU or distributed simulations as physical multi-GPU support.
  - Keep experimental opt-in features (GLM Tier-B/C) and research-only `NO-GO` tracks (QST) distinct from unsupported hardware.

---

## 2. PyPI Package Metadata Notes (`v0.1.1-alpha.1` / `0.1.1a1`)

Snapshot of `pyproject.toml` (`version = "0.1.1a1"`, `dependencies = []`, `Apache-2.0`, `requires-python = ">=3.10"`):

- **Already in place:** Zero runtime dependencies, `license = "Apache-2.0"`, `license-files = ["LICENSE", "THIRD_PARTY_LICENSES.txt"]`, `[project.urls]` (`Homepage`, `Repository`, `Documentation`, `Changelog`, `Issues`), `[project.optional-dependencies]` (`cuda = ["zwaan-inference-cuda==0.1.1a1; sys_platform == 'linux' and platform_machine == 'x86_64'"]`), Python `3.10–3.14` classifiers.
- **Follow-up items for the next maintainer-approved release PR:**
  1. Consider adding `"NOTICE"` to `license-files` if distribution policy requires it alongside `LICENSE` and `THIRD_PARTY_LICENSES.txt`.
  2. Consider adding a `Security` link under `[project.urls]` pointing to `SECURITY.md`.
  3. Keep `docs/packaging/pypi-readme.md` synchronized with root `README.md` (already aligned on `0` GGML patches, `f16` default KV, MoE-first benchmark order, accurate opt-in flags, and `159`-entry registry counts).
  4. Do not bump `version` or republish existing releases without explicit maintainer approval.

---

## 3. Documentation Site Navigation Skeleton

Works with plain GitHub browsing (hub: [`docs/README.md`](../README.md)), MkDocs Material, or Starlight without adding new dependencies:

```text
docs/
├── index (README.md / README_TR.md)
├── Getting Started & Installation
│   ├── docs/getting-started/README.md (quickstart, troubleshooting)
│   └── docs/installation/README.md (building from source, Windows, macOS)
├── Guides & References
│   ├── docs/configuration/README.md
│   ├── docs/api/README.md (core C99 ABI, extension ABI, OpenAI compatibility)
│   └── docs/guides/ (CLI/Python/HTTP, config & troubleshooting, matrices)
├── Architecture & Compatibility
│   ├── docs/architecture/README.md
│   └── docs/hardware/README.md (5-tier platform matrix, compatibility registry)
├── Benchmarks & Research
│   ├── docs/benchmarks/README.md
│   ├── docs/measurements/README.md (immutable raw ledgers)
│   └── docs/research/README.md (ZAEF GLM opt-in, QST NO-GO)
└── Releases, Deployment & Governance
    ├── docs/releases/README.md
    ├── docs/deployment/README.md
    ├── docs/roadmap/README.md
    └── docs/development/README.md (CONTRIBUTING, SECURITY, SUPPORT, GOVERNANCE)
```

**Search hygiene rules:** Clear H1 headings containing concrete terms (`GGUF`, `Rust`, `C++`, `CUDA`, `zero libllama`, `low VRAM`, `MoE`), descriptive alt text on images/SVGs, links pointing to `main` (never `scratch/`), and visible separation between physically verified, hosted-CI, compile-only, experimental, and unsupported targets.
