# Contributing to Zwaan Inference

Thank you for your interest in contributing to Zwaan Inference. This repository prioritizes small, measurable, well-tested changes over speculative abstractions.

## Engineering Principles

- **Minimum intervention and abstraction:** Solve the concrete problem cleanly; avoid wrapper layers, plugin frameworks, or hardcoded model/GPU name heuristics.
- **Correctness and resource safety first:** Never trade numerical integrity, memory safety, or cancellation rollback for speed.
- **Measure before optimizing:** Performance PRs must include reproducible before/after benchmarks, separating cold vs. warm runs and disclosing outliers.
- **Preserve native independence:** Do not introduce new `llama_*` or `ggml_*` types into `include/zwaan_engine.h` or link `libllama` into `libzwaan_native_*`.

## Getting Started

1. Fork `zwaan-labs/zwaan-inference` and create a descriptive branch from `main`.
2. Build and test locally (see [Testing Guide](docs/development/testing.md)):
   ```bash
   cargo test --manifest-path rust/Cargo.toml --workspace
   python3 -m pytest -q tests/test_import_hygiene.py tests/test_python_client.py tests/test_pr_policy.py
   cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o /tmp/test_zwaan_c99_abi && /tmp/test_zwaan_c99_abi
   ```
3. Keep commits atomic using [Conventional Commits](https://www.conventionalcommits.org/) (`feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `chore`, `ci`).

## Pull Request Policy & Review Expectations

- **Focused PRs & large changesets:** Smaller, focused PRs are usually faster to review (informational guidance triggers at >500 meaningful lines; >1,000 lines is often easier to review when split into logical commits, excluding lockfiles, patches, generated/binary assets, and historical measurements). Line count alone is **never** a reason for rejection, blocking, or automatic deprioritization — see [AI_POLICY.md](AI_POLICY.md#6-large-changesets) for what to include in large changesets.
- **Concurrent PR guidance (never auto-closed):** To keep review throughput healthy, new contributors are asked to keep up to **2** active open PRs (returning merged contributors: up to **3**). Draft PRs count toward the limit; PRs labeled `status: blocked`, `status: on hold`, or maintainer-applied `status: pr-limit-override` are excluded. Exceeding this limit adds an informational `status: pr-limit` label and a single marker-updated comment — older valid PRs are never blocked and PRs are never automatically closed.
- **Maintainer exemption (`effective role_name`, fail-closed):** Automated PR-limit exemption checks the author's effective repository role via GitHub's repository permission API (`role_name` in `admin` or `maintain`) and is completely decoupled from `.github/CODEOWNERS`. Raw `MEMBER` or `COLLABORATOR` association never grants exemption on its own; if the permission API fails, the policy fails closed (no automatic exemption), while explicit `status: pr-limit-override` remains available to maintainers.
- **AI-assisted development & contributor responsibility:** AI-assisted and AI-generated contributions are explicitly welcome under identical review standards and with zero artificial LOC or AI-percentage limits, provided you understand every change, verified it locally, remain accountable during review, and complete the disclosure checklist in `.github/PULL_REQUEST_TEMPLATE.md`. See [AI_POLICY.md](AI_POLICY.md) and [AGENTS.md](AGENTS.md).
- **Discussions vs. Issues:**
  - Start open-ended design proposals in [Discussions — Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs), exploratory benchmarks in [Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research), prototypes in [Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features), and active multi-PR planning in [Contributor Coordination](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/contributor-coordination).
  - Open tracked Issues for reproducible bugs, measured regressions, concrete model-support work items, or accepted RFC implementations ([`docs/rfc/0000-template.md`](docs/rfc/0000-template.md)).

## Hardware & Benchmark Reports

Even without writing code, hardware reports on GPUs/CPUs we do not own directly are highly valuable. Run `zwaan bench --share --hardware-only --markdown` (strictly local, zero automatic telemetry) and share it in [Discussions — Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports), submit a structured [Benchmark Results](https://github.com/zwaan-labs/zwaan-inference/issues/new?template=benchmark_results.yml) issue, or open a **Hardware Compatibility Issue** if reporting a concrete bug. Full instructions live in the [Voluntary Community Hardware Validation Program](docs/community/hardware-validation-program.md).

For support expectations and maintenance-mode lifecycle policy see [SUPPORT.md](SUPPORT.md), for accessibility scope see [ACCESSIBILITY.md](ACCESSIBILITY.md), and for community standards/moderation policies see [docs/community/moderation-and-community-checklist.md](docs/community/moderation-and-community-checklist.md).
