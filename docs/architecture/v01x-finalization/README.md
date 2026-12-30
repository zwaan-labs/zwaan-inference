# Legacy Performance Audit & `v0.1.x` Finalization

Audit baseline: `origin/main` @ `bbc7204` (post-Rust-first R0–R5, PRs [#119](https://github.com/zwaan-labs/zwaan-inference/pull/119), [#123](https://github.com/zwaan-labs/zwaan-inference/pull/123), [#124](https://github.com/zwaan-labs/zwaan-inference/pull/124), [#125](https://github.com/zwaan-labs/zwaan-inference/pull/125), [#132](https://github.com/zwaan-labs/zwaan-inference/pull/132), [#133](https://github.com/zwaan-labs/zwaan-inference/pull/133)).

Research branch: `research/legacy-perf-audit-v01x` (docs-only; zero production code, ABI, GGML, version, or release changes).

## Documents

| Document | Scope |
| --- | --- |
| [argus-legacy-performance-audit.md](argus-legacy-performance-audit.md) | Part A — Static/evidence audit separating inactive ARGUS source files (`0 ns` runtime cost) from real initialization, per-token FFI/env, copy, and architectural overheads, plus 6 controlled A/B experiment designs (`DESIGNED — NOT EXECUTED`). |
| [final-legacy-retirement-plan.md](final-legacy-retirement-plan.md) | Part B — Verified inventory of all remaining ARGUS-era trees, build flags, scripts, Rust subprocess/config paths, and CI jobs, with staged retirement plan `L1–L4` preserving unmodified upstream `llama.cpp 1579b02` validation. |
| [issue-consolidation-report.md](issue-consolidation-report.md) | Part C — Disposition of all 39 open GitHub issues (`39 -> 15` open) and Project #2 synchronization under the updated Issue Closure Policy. |
| [v01x-optimization-roadmap.md](v01x-optimization-roadmap.md) | Part D — Already-landed Z10-B wins, ranked `O1–O15` internal optimization candidates, preserved `NO-GO` registry, and `v0.2.x` research backlog. |
| [../../hardware/compatibility.md](../../hardware/compatibility.md) | Consolidated Hardware & Checkpoint Validation Backlog (`NOT TESTED` status retained explicitly). |

## Release Boundaries

| Release Track | Strategic Scope |
| --- | --- |
| **`v0.1.1-alpha.2`** | Current validation campaign: integrate/validate Draft PR [#131](https://github.com/zwaan-labs/zwaan-inference/pull/131) (`#29`, `#126`, `#129`), execute Tesla T4 `#127` replay/inversion checks, verify `O1–O2` if approved, keep `macOS arm64` CI green. |
| **`v0.1.2`** | First normal stable release: close remaining active defects (`#18`, `#29`, `#30`, `#34`, `#37`, `#39`, `#41`, `#43`, `#45`, `#68`, `#126–#129`), deliver high-ROI `v0.1.x` internal perf items (`O1–O8`), complete `L1–L2` CI/oracle decoupling. |
| **Remaining `v0.1.x`** | Complete `L3–L4` legacy retirement (subprocess removal after native `zwaand` `ext_ffi` wiring, schema-v4 config cutoff), finish `O9–O15` internal optimizations. |
| **`v0.2.x`** | New architectural research and external engine evaluation: persistent KV/hybrid serialization (`#31`), distributed multi-node / structured outputs (`#44`), upstream GGML fixes (`#35`, `#36`), GHCR builder (`#50`), and clean-room evaluation of external runtimes. |

## Coordination & Guardrails

- **John6666 agent & Draft PR [#131](https://github.com/zwaan-labs/zwaan-inference/pull/131):** Open PR #131 (`fix/john6666-adaptive-telemetry-cuda`) modifies `zwaan_adaptive_exec.h`, `zwaan_qwen2_runner.h`, `zwaan_qwen2_create.cpp`, `zwaan_qwen2_eval.cpp`, `zwaan_qwen2_eval_batch.inl`, `zwaan_qwen2_eval_mixed.cpp`, `zwaan_qwen2_eval_split.cpp`, `zwaan_qwen2_runner.cpp`, `policy/adaptive_cost.rs`, `test_zwaan_z10f_adaptive_serving.cpp`, `test_cuda_linux_soname_discovery.py`, and `zwaan/_native_loader.py`. This research branch touches **zero** overlapping files.
- **Frozen invariants:** Public C99 ABI v1 (`47` core + `57` extension exports), unmodified upstream GGML `1579b02545274244eb159d204218d8dfab37baf0` (`0` patches).
- **Execution boundaries honored:** No GPU/Colab sessions started, no heavy local compilation executed, no production code modified, no direct push to `main`, no version bump or release created.
