# Accessibility

This document describes the current accessibility scope, practical design choices, known limitations, and feedback channels for Zwaan Inference.

## Scope

Zwaan Inference currently ships developer-facing interfaces only — there is **no bundled graphical user interface (GUI)**:

- Command-line tools (`zwaan`, `zwaand`)
- Local OpenAI-compatible HTTP/SSE API
- C99 ABI (`include/zwaan_engine.h`) and Python SDK (`zwaan`)
- Markdown documentation and GitHub issue/discussion templates

## Current Practical Practices

- **Structured, machine-readable output:** Diagnostics and metadata support `--json` modes (`zwaan doctor --json`, `zwaan version --json`, `zwaan bench --share`) alongside plain UTF-8 text output and deterministic exit codes.
- **No color-only status signaling:** CLI output uses explicit text labels (for example, `OK`, `PASS`, `FAIL`, `WARN`, `ERROR`) rather than relying solely on terminal colors. Respecting `NO_COLOR` and non-TTY plain output remains a goal for interactive commands.
- **Structured documentation and templates:** Docs and GitHub forms use hierarchical headings, tables, descriptive labels, and fenced code blocks with language tags. Tables are kept concise where feasible for screen-reader navigation.
- **Keyboard-first CLI and GitHub workflows:** All engine operations are scriptable via CLI flags, HTTP endpoints, and APIs without mouse-only workflows.

## Compliance Status & Known Limitations

- **No formal accessibility audit or certification has been performed.** Zwaan Inference makes **no claim of compliance** with WCAG, Section 508, EN 301 549, or any similar standard.
- Interactive CLI spinners, streaming ANSI formatting, or wide ASCII tables may degrade screen-reader usability in some terminals; pipe commands with `--json` when consuming output programmatically.
- External websites, third-party tools, or GitHub's own web UI are governed by their respective accessibility statements.

## Reporting Accessibility Barriers

If you encounter a readability, screen-reader, terminal-output, color-contrast, or documentation barrier:

- Open a [Bug Report](https://github.com/zwaan-labs/zwaan-inference/issues/new?template=bug_report.yml) or [Documentation issue](https://github.com/zwaan-labs/zwaan-inference/issues/new?template=documentation.yml) describing your terminal/reader, command, and suggested improvement.
- For private feedback, contact the maintainer listed in [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Accessibility improvements are triaged alongside usability and documentation fixes on a best-effort basis; see [SUPPORT.md](SUPPORT.md).
