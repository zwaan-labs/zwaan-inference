# Compatibility Expansion Wave Policy (`#60` Phase B)

> **Status:** Active Z8 policy document (`2026-12-26`, Phase B deliverable for Issue `#60`)
> **Program Issues:** `#59` (recurring program), `#60` (Phase B policy + weekly workflow), `#61` (automated matrix & oracle harness), Discussion `#62`
> **Release Gate Alignment:** [`docs/roadmap/release-strategy-v3.md §5`](../roadmap/release-strategy-v3.md#5-permanent-external-hardware--architecture-validation-gate-pre-release--stable)
> **Capability Source of Truth:** [`docs/architecture/z8-capability-matrix.md`](z8-capability-matrix.md) (extending [`z4-architecture-matrix.md`](z4-architecture-matrix.md))

## 1. Program Purpose & Cadence

Zwaan Inference tracks rapidly evolving open-weight LLM architectures, GGUF quantization formats, tokenizers, and chat templates through a structured, **recurring Compatibility Expansion Wave** executed **every 2 sprints** (Wave 1 aligned with Z8).

- **No silent chasing:** New upstream architectures are triaged by reusable architectural primitives (MLA, SWA, QSA, MoE routing, recurrent state, RoPE variants, quant dtypes, pre-tokenizers), never by ad-hoc per-model hacks.
- **Deduplication rule:** Before opening any new tracking issue, cross-check existing umbrella and primitive issues (`#26`–`#28`, `#32`, `#37`, `#43`, `#51`–`#55`, `#96`) and Discussion `#62`.
- **Single native runtime:** All expansion preserves `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, zero new GGML patches (note pre-existing interim `engine/patches/ggml-cpu-q40-repack-pr33386.patch` tracked for removal under `D-04`/`Z10B-40`), and the frozen `47` `T zwaan_*` C ABI v1 exports (unless a separate ABI RFC is explicitly approved).

## 2. Classification, Admission & Promotion Policy

Every model variant, quantization format, tokenizer, chat template, KV mode, and backend cell is graded independently using both the Z8 executive tier (`Full / Partial / Experimental / Unsupported / Not Physically Tested`) and the exact 6-label taxonomy defined in [`z8-capability-matrix.md §1`](z8-capability-matrix.md#1-dual-status-taxonomy):

| Promotion Transition | Mandatory Evidence Gate |
| --- | --- |
| `UNSUPPORTED` -> `IMPLEMENTED_UNVERIFIED` | Code parses metadata/tensors strictly, fails closed on invalid shapes/dtypes, preserves `47/47` C ABI and `<1000L` file ceiling. Never advertised as supported. |
| `IMPLEMENTED_UNVERIFIED` -> `VERIFIED_SYNTHETIC` | Synthetic GGUF differential test matches pinned reference oracle (`1579b02` or approved independent oracle) on stated backend(s), plus negative fail-closed tests. Must be labeled `Not Physically Tested`. |
| `VERIFIED_SYNTHETIC` -> `PARTIAL` | Real released checkpoint passes a subset of dimensions (e.g., graph exact while tokenizer/template/SM75/serving remains incomplete). Gaps listed explicitly. |
| `PARTIAL` / `EXPERIMENTAL` -> `VERIFIED_REAL_MODEL` | Real released GGUF passes matched differential parity (CPU + stated GPU), tokenizer/template parity (incl. Unicode/Turkish/special markers where applicable), KV/serving checks, and multi-chunk PPL/quality gates (`#37`, `#61`) with saved SHA-256 provenance. |
| Lossy KV / quant promotion (`EXPERIMENTAL` -> default) | Explicit opt-in policy review, multi-chunk PPL + KL + long-context EOS regression suite (no silent default change; `f16` stays lossless default). |

**Prohibited claims:**
- Never infer compatibility from model names, marketing labels, or parameter counts.
- Never promote synthetic fixtures to `VERIFIED_REAL_MODEL` or claim physical hardware results without logs from that hardware.
- Never silently dequantize unsupported weight dtypes into high-RAM/VRAM `F16`/`F32` buffers; fail closed with an exact diagnostic.

## 3. Per-Wave Execution Loop & Oracle Methodology (`#61`)

Each Compatibility Expansion Wave runs four bounded stages:

1. **Upstream Discovery (read-only):** Diff pinned substrate (`1579b02` or bumped pin) `src/models/*.cpp`, `ggml.h` (`enum ggml_type`), and `src/llama-vocab.cpp` pre-tokenizers/templates against [`z8-capability-matrix.md`](z8-capability-matrix.md) and `#26`–`#30`/`#51`–`#55`. Classify new items by reusable primitive dependency.
2. **Real-Model Header Inventory:** Run read-only header/KV/tensor-dtype inspection (e.g., `parse_gguf_inventory.py`) on available released GGUF checkpoints — never mmap multi-GB weights solely to read headers. Record main model vs shard vs `mmproj` vs `mtp` roles and `quantize.imatrix.*` / `split.*` metadata.
3. **Standardized Validation Harness (`#61`):** Execute across available runner tiers (`CPU`, `SM86`, optional Colab `SM75` via `#57` substrate reuse, optional `>=48 GB` high-RAM host for `#28`). Enforce matched oracle config (`use_extra_bufts=false` and `offload_kqv/op_offload=false` for CPU-vs-CPU parity; `nootxlm` protocol for runtime benchmarks). Mark absent tiers explicitly `NOT_TESTED` / `NOT_RUN`.
4. **Structured Matrix Diff & G5 Independence:** Emit machine-readable JSON + Markdown 6-label capability diffs with scrubbed hardware fingerprints, model SHA-256 prefixes, and package digests. Track independent reproducible oracle snapshots so retiring `llama.cpp` reference jobs (G5, `#43`) never leaves supported families without regression oracles.

## 4. CI Isolation & Security Rules

- **External hardware isolation:** Colab T4 / high-RAM / Windows / Mac availability **must never** block mandatory deterministic PR/release CI gates (aligned with [`release-strategy-v3.md §5.3`](../roadmap/release-strategy-v3.md#53-honesty--ci-isolation-rules)).
- **Weekly discovery workflow constraints:** Any automated upstream discovery workflow must be strictly read-only (`permissions: contents: read`), trigger on `schedule` (weekly) + `workflow_dispatch`, pin every GitHub Action by full commit SHA, never push commits or open PRs automatically, and never download multi-GB model weights.
- **No secret leakage:** Workflows and exported JSON provenance bundles contain zero tokens, zero home directory paths, and zero unredacted host identifiers.

## 5. Required Handoff Items for `z77` (Out of Scope for `sprint/z8-inventory`)

Because `.github/workflows/*`, `docs/roadmap/*`, and `AGENTS.md` are outside `sprint/z8-inventory`'s claimed file set, the following `#60` items are recorded here for `z77` / repo-maintainer serialization:

1. **Add `.github/workflows/compatibility-discovery.yml`** (weekly read-only cron + `workflow_dispatch`, SHA-pinned actions, `permissions: contents: read`): inspect upstream `llama.cpp` `src/models/*.cpp` and `ggml.h` `enum ggml_type` (API/sparse metadata only, zero weight downloads), diff against `docs/architecture/z4-architecture-matrix.md` / `docs/architecture/z8-capability-matrix.md` and issues `#26`–`#30`/`#51`–`#55`, and upload a read-only Markdown/JSON workflow artifact summary.
2. **Add cross-links in `docs/roadmap/post-alpha-backlog.md` and `docs/roadmap/release-strategy-v3.md §5`** pointing to [`docs/architecture/compatibility-expansion-policy.md`](compatibility-expansion-policy.md), [`docs/architecture/z8-capability-matrix.md`](z8-capability-matrix.md), and [`docs/architecture/z8-format-quant-contract.md`](z8-format-quant-contract.md).
3. **Add reference line in `AGENTS.md`** (if present on `main`) linking `docs/architecture/compatibility-expansion-policy.md` so future contributors follow the wave taxonomy and fail-closed promotion rules.
4. **Update Issue `#60` checklist** once items 1–3 land alongside this policy doc (closes Phase B).
