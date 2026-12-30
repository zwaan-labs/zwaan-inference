# Research & ZAEF

Entry point for Zwaan Inference research tracks, architecture intelligence audits, upstream GGML defect investigations, and empirical `GO` / `NO-GO` decisions. Research and experimental tracks are **distinct from production defaults** unless explicitly noted as promoted.

## Active & Major Research Tracks

| Track | Entry / Report | Status |
| --- | --- | --- |
| **ZAEF (GLM Tier-B/C & QST)** | [zaef/README.md](zaef/README.md) | GLM: **opt-in, experimental, default-OFF** (`v0.1.1-alpha.1`) · QST: **research-only, `NO-GO`** |
| **Z10-A Architecture Intelligence (`D-01`..`D-11`)** | [z10a/README.md](z10a/README.md) | Completed read-only audit & decision ledger |
| **Z10-B Integrated Re-Audit & Index** | [z10b/b0-integrated-reaudit.md](z10b/b0-integrated-reaudit.md) · [z10b/b7-deliverables-index.md](z10b/b7-deliverables-index.md) | Completed sprint audit records |
| **Upstream GGML FlashAttention FP16 Accum (`#35`)** | [ggml-fattn-fp16acc/README.md](ggml-fattn-fp16acc/README.md) | Open upstream defect reproducer (`1579b02` unmodified) |
| **Upstream GGML MMQ `initcheck` (`#36`)** | [ggml-mmq-initcheck/README.md](ggml-mmq-initcheck/README.md) | Open upstream uninitialized-read note (not suppressed) |
| **CPU, KV & Competitive Studies** | [project-zero-cpu-inference.md](project-zero-cpu-inference.md) · [z5-competitive-architecture-study.md](z5-competitive-architecture-study.md) · [z10f-kv-packing-eval.md](z10f-kv-packing-eval.md) | Comparative audits & evals |

## Key Z10-A Documents

- [01-architecture-atlas.md](z10a/01-architecture-atlas.md) — End-to-end 27-subsystem architecture map
- [04-competitive-architecture-comparison.md](z10a/04-competitive-architecture-comparison.md) — Comparison across 21 inference ecosystems
- [06-roofline-and-bottleneck-analysis.md](z10a/06-roofline-and-bottleneck-analysis.md) — Roofline and memory/PCIe bottleneck analysis
- [09-experimental-prototype-results.md](z10a/09-experimental-prototype-results.md) — Isolated prototype results (`P1`–`P4`) and PLE re-evaluation
- [11-ranked-optimization-backlog.md](z10a/11-ranked-optimization-backlog.md) — Ranked optimization backlog
- [12-research-decision-ledger.md](z10a/12-research-decision-ledger.md) — Binding maintainer decisions (`D-01`..`D-11`)

## Empirical `GO` / `NO-GO` Outcome Ledger

Both positive and negative experimental results are preserved to prevent repeating failed paths:

| Experiment / Line | Verdict | Key Evidence |
| --- | --- | --- |
| **GGML patch removal (`pr33386`, `D-04`)** | **`GO` (Adopted)** | Removed in `f43162f`; zero regression on dense CPU & MoE (`1579b02` unmodified) |
| **Physical P-cores default (`-t`) over SMT** | **`GO` (Adopted)** | Outperformed SMT across tested non-MoE models (`1.11×`–`7.1×` on legacy reference matrix) |
| **GLM Tier-B/C Elastic Memory (ZAEF)** | **Opt-in Experimental** | Memory-safety & `24/24` parity PASS on Tesla T4; `-10.3%` tok/s & `+46.0 MiB` at small `n_ctx=512` disclosed — see [zaef/README.md](zaef/README.md) |
| **QST Split-Tier Co-Execution (ZAEF)** | **`NO-GO` (Excluded)** | Physical CUDA `Q8_1` / CPU `Q8_K` seam confirmed on Tesla T4; `q4_K` & `q6_K` failed frozen numerical gates |
| **Naive Dynamic LRU `ExpertCache`** | **`NO-GO` (Rejected)** | Disabled on PCIe Gen3 x4 (`D-02`) |
| **Dense/Hybrid `CPU_REPACK` Safe Default** | **`NO-GO` (Rejected)** | Blocked batched CUDA prefill (`-19.1%` to `-60.2%` prefill regression); kept opt-in only |
| **Custom cell-level mixed-precision KV** | **`NO-GO` (Rejected)** | Native `q8_0` / `-ctk q8_0 -ctv q4_0` dominated custom sink/recent/layer schemes |
| **New hot/cold KV policy (`s1-f16`)** | **`NO-GO` (Rejected)** | Regressed P3 and mirror coverage on 64K–131K frontier; see [`../kv-tier-evidence.md`](../kv-tier-evidence.md) |
| **KV sparsity lossless RLE/BP/BPXOR** | **`NO-GO` (Rejected)** | `0.000%` zeros on `SmolLM2-135M`; `0.992×` expansion |

## Related Documents

- [KV Tier Evidence](../kv-tier-evidence.md) — Offline KV placement comparison tool and findings
- [Auto Memory Config Experiment](../auto-memory-config-experiment.md) — CPU-only reproducible `--num-ctx auto` / `--kv-cache-type auto` test
- [Performance Research Backlog](../PERF_RESEARCH_BACKLOG.md) — Open performance hypotheses and backlog
- [Raw Measurement Ledgers](../measurements/README.md) — Machine-generated JSON/JSONL artifacts
