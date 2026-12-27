# Community Outreach & Public Channel Tracker

> **Snapshot date:** `2026-12-27` (`sprint/z10f-docs`, Wave 4A, base `bf499e5`).  
> **Scope & integrity rules:** Read-only public tracking only — zero external posts, votes, comments, or automated outreach were performed. Never invent canonical URLs, engagement counts, endorsements, or adoption claims. Pre-release `v0.1.0` announcement drafts remain **unapproved / `DO NOT POST`** ([`community-announcements.md`](../visibility-drafts/community-announcements.md), [`v0.1.0-draft.md`](../releases/v0.1.0-draft.md)).

## Status Legend

- `PUBLISHED` — Canonical URL confirmed via repository record or explicit owner report (public read-only status noted accurately where live HTTP could not be fetched inside the sandbox).
- `PENDING` — Draft prepared or submission awaiting maintainer approval (`D-08`) / platform moderation.
- `REMOVED` — Post confirmed removed or deleted.
- `INACCESSIBLE` — Known canonical URL could not be retrieved directly (e.g., sandbox firewall / HTTP `403`).
- `URL_PENDING_OWNER` — Public search index showed a possible match (or no match) without a directly verified canonical URL; owner supplies or confirms the exact permalink.

---

## 1. Public Channel Matrix

| Channel | Status | Canonical URL | Author / Category / Title | Verification Notes (`2026-12-27`) |
| --- | --- | --- | --- | --- |
| **GitHub Discussions** | `PUBLISHED` | [zwaan-labs/zwaan-inference/discussions](https://github.com/zwaan-labs/zwaan-inference/discussions) | 7 categories (`hardware-reports`, `performance-research`, `architecture-rfcs`, `contributor-coordination`, `experimental-features`, `roadmap`, `q-a`) | Category links verified in `README.md` / `README_TR.md`; 5 structured YAML templates present under `.github/DISCUSSION_TEMPLATE/`. Live post counts not polled. |
| **Hugging Face Forums** | `PUBLISHED` *(live fetch `INACCESSIBLE` in sandbox)* | [Topic `194039`](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039) | *"Zwaan Inference: building a native LLM inference engine on a 4 GB VRAM laptop"* | Canonical URL & replies `#2, #4, #6, #9, #12, #13, #14, #15, #17` already cited in repo docs (`docs/benchmarks/methodology.md`, `nootxlm-matched-comparison-protocol.md`, `docs/research/ggml-fattn-fp16acc/README.md`). Indexed by `search_web`. Sandbox `curl -sI` returned HTTP `403` (proxy/firewall), so current live moderation/activity state was not independently fetched. |
| **Reddit — `r/LocalLLM`** | `PUBLISHED` | [r/LocalLLM `1yux5vo`](https://www.reddit.com/r/LocalLLM/comments/1yux5vo/) | `u/ZwannFrederick1` (`2026-12-27`, flair: `Discussion`) — *"Running a 26B MoE at 34 tok/s on a 4GB GPU — Building an open-source inference engine"* | Verified URL/author/date/title/flair recorded from owner/coordinator report; corroborated by `search_web` index. Live moderation/removal state and engagement counts not fetched. |
| **Reddit — `r/LLMDevs`** | `URL_PENDING_OWNER` | *(awaiting owner-confirmed permalink)* | Index snippet title: *"Building a hardware-adaptive LLM inference engine in Rust/C++ — native GGUF execution, MoE and heterogeneous memory"* | Public `search_web` returned a matching entry behind a redirect token rather than a directly verified canonical URL. Per anti-fabrication rules, the synthesized search URL is **not** pasted here until confirmed by the owner. |
| **Reddit — `r/LocalAIStack`** | `URL_PENDING_OWNER` | *(awaiting owner-confirmed permalink)* | Index snippet: `u/ZwannFrederick1` — *"Running a 26B MoE locally with just 4GB VRAM — Building an alternative GGUF inference engine"* | Public `search_web` returned a matching entry behind a redirect token and explicitly noted a `"slug format variant"`. Not treated as a verified canonical URL until confirmed by the owner. |
| **DEV Community (`dev.to`)** | `URL_PENDING_OWNER` | *(awaiting owner-confirmed permalink)* | Index snippets: (1) *"Building an Open-Source LLM Inference Engine on a Laptop with 4 GB of VRAM"*; (2) *"Running a 26B MoE on a 4GB GPU at 34 tok/s: What Building Zwaan Taught Me About Adaptive Inference"* | Public `search_web` returned two matching entries behind redirect tokens without live HTTP confirmation. Recorded as `URL_PENDING_OWNER` until owner confirms exact live URLs and publication status. |
| **Hacker News (`news.ycombinator.com`)** | `URL_PENDING_OWNER` | *(none indexed)* | No `"Zwaan Inference"` or `"Show HN"` thread found | Public `search_web` queries (`"Zwaan Inference" site:news.ycombinator.com`, `"Show HN" "Zwaan" site:news.ycombinator.com`) returned zero indexed submissions as of `2026-12-27`. Confirm whether an unindexed submission exists or whether HN remains `PENDING` post-`v0.1.0` approval. |
| **`v0.1.0` Stable Release Announcements** | `PENDING` | *(not published)* | Draft copy in [`docs/visibility-drafts/community-announcements.md`](../visibility-drafts/community-announcements.md) | **Gated (`D-08`):** `v0.1.0` is not approved, tagged, or published. Do **not** post until Wave 3 validation, final `verifier` `GO`, checksums/SBOM, and explicit maintainer sign-off complete. |

---

## 2. Verified GitHub Discussions Categories

| Category | Template Present | Purpose |
| --- | --- | --- |
| `hardware-reports` | `.github/DISCUSSION_TEMPLATE/hardware-reports.yml` | Voluntary anonymized `zwaan bench --share --hardware-only --markdown` and external GPU/OS reports |
| `performance-research` | `.github/DISCUSSION_TEMPLATE/performance-research.yml` | Controlled benchmark protocols (`nootxlm`, `BENNY-9.3`), methodology notes, regressions |
| `architecture-rfcs` | `.github/DISCUSSION_TEMPLATE/architecture-rfcs.yml` | Design proposals, C ABI v1/additive sidecar discussions (`D-ABI-1..3`, `D-SUB-4`) |
| `contributor-coordination` | `.github/DISCUSSION_TEMPLATE/contributor-coordination.yml` | Scoped contributor onboarding and task coordination ([`rust-contributor-tasks.md`](rust-contributor-tasks.md)) |
| `experimental-features` | `.github/DISCUSSION_TEMPLATE/experimental-features.yml` | Opt-in / `EXPERIMENTAL` features (`Q4_0` KV, `ZWAAN_CPU_REPACK`, `ZWAAN_PLE_CONT`, `meta_controller_enabled`) |
| `roadmap` | *(none)* | Milestone tracking and Z-Reset maintenance-mode direction |
| `q-a` | *(none)* | General setup, troubleshooting, and usage questions |

---

## 3. Repository-Cited External Community Technical References

These community contributions are already attributed in-repo and are tracked strictly for technical provenance (not promotional reach):

- **Hugging Face `nootxlm` (`topic 194039` posts `#6`, `#12`, `#13`, `#14`):** Matched comparison protocol & run sheet included with explicit Apache-2.0 permission ([`docs/benchmarks/nootxlm-matched-comparison-protocol.md`](../benchmarks/nootxlm-matched-comparison-protocol.md)) and `D-11` observed-vs-enforced safety caveat.
- **Benny Labs (`topic 194039` posts `#2`, `#9`, `#15`, `#17` & [external HF post](https://huggingface.co/posts/bennylabs/641899361820795)):** `BENNY-9.3` state-reuse hit-rate profitability framing, batch-order permutation audit suggestion, and `fattn-mma-f16` `VKQ_C` experiment proposal.
- **`@Alias4D` (GitHub issue `#96`):** Windows `v0.1.0-beta.5` 32K `q4_0` report (referenced in `README.md` / `docs/releases/v0.1.0-draft.md`).

---

## 4. Reporting Guardrails & Owner Follow-Up Checklist

- **Zero fabricated metrics:** Do not record upvote counts, view counts, star counts, or replies unless directly observed and timestamped by the owner.
- **Hardware & claim honesty:** External threads citing `26B MoE at 34 tok/s on a 4GB GPU` reflect prior RTX 3050 Ti `SM86` warm-cache measurements (separate from independent Colab `SM75` `COLAB_INDEPENDENT_HW` runs, `is_rtx_3050_ti: false`). Any follow-up post must preserve that separation and `D-04` (`pr33386` `INTERIM_RETAINED`) honesty.
- **Zero telemetry:** Keep all community hardware-report asks strictly voluntary and local-only ([`hardware-validation-program.md`](hardware-validation-program.md)).
- **Owner follow-ups:**
  1. Confirm live status/moderation of `r/LocalLLM` (`1yux5vo`) and HF topic `194039` outside the sandbox.
  2. Supply exact canonical URLs (or mark `REMOVED` / `PENDING`) for `r/LLMDevs`, `r/LocalAIStack`, both `dev.to` articles, and Hacker News.
  3. Approve or hold [`docs/visibility-drafts/community-announcements.md`](../visibility-drafts/community-announcements.md) only after `v0.1.0` readiness gates clear.
