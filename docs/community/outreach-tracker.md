# Community Outreach & Public Channel Tracker

> **Snapshot date:** `2026-12-28` (`sprint/z10f-docs`, Wave 4C, base `0f5fc9d`).  
> **Scope & integrity rules:** Read-only public tracking only — zero external posts, votes, comments, or automated outreach were performed by this sprint. Never invent canonical URLs, engagement counts, endorsements, or adoption claims. Pre-release `v0.1.0` announcement drafts remain **unapproved / `DO NOT POST`** ([`community-announcements.md`](../visibility-drafts/community-announcements.md), [`v0.1.0-draft.md`](../releases/v0.1.0-draft.md)).

## Status Legend

- `PUBLISHED` — Canonical URL confirmed by owner verification or repository record (live HTTP status/moderation is noted honestly where sandbox proxy blocked direct fetch).
- `PENDING` — Draft prepared or release announcement awaiting maintainer approval (`D-08`).
- `REMOVED` — Post confirmed removed or deleted.
- `INACCESSIBLE` — Known canonical URL could not be retrieved directly inside the sandbox.

---

## 1. Public Channel Matrix (All 8 Owner-Verified URLs + GitHub Discussions)

| Channel | Status | Canonical URL | Topic / Date / Notes (`2026-12-28`) |
| --- | --- | --- | --- |
| **GitHub Discussions** | `PUBLISHED` | [zwaan-labs/zwaan-inference/discussions](https://github.com/zwaan-labs/zwaan-inference/discussions) | 7 categories (`hardware-reports`, `performance-research`, `architecture-rfcs`, `contributor-coordination`, `experimental-features`, `roadmap`, `q-a`); 5 YAML templates under `.github/DISCUSSION_TEMPLATE/`. Live post counts not polled. |
| **Reddit — `r/LocalAIStack`** | `PUBLISHED` | https://www.reddit.com/r/LocalAIStack/comments/1yux9vk/running_a_26b_moe_locally_with_just_4gb_vram/ | Owner-verified URL (`2026-12-27` thread); topic: *"Running a 26B MoE locally with just 4GB VRAM"*. Live moderation/engagement not polled inside sandbox. |
| **Reddit — `r/LLMDevs`** | `PUBLISHED` | https://www.reddit.com/r/LLMDevs/comments/1yux9cq/building_a_hardwareadaptive_llm_inference_engine/ | Owner-verified URL (`2026-12-27` thread); topic: *"Building a hardware-adaptive LLM inference engine"*. Live moderation/engagement not polled inside sandbox. |
| **Reddit — `r/LocalLLM`** | `PUBLISHED` | https://www.reddit.com/r/LocalLLM/comments/1yux5vo/running_a_26b_moe_at_34_toks_on_a_4gb_gpu/ | Owner-verified URL (`u/ZwannFrederick1`, posted `2026-12-27`, flair: `Discussion`); topic: *"Running a 26B MoE at 34 tok/s on a 4GB GPU"*. Live moderation/engagement not polled inside sandbox. |
| **DEV Community (`dev.to`) — Follow-up** | `PUBLISHED` | https://dev.to/zwannfrederick/running-a-26b-moe-on-a-4gb-gpu-at-34-toks-what-building-zwaan-taught-me-about-adaptive-inference-3onm | Owner-verified URL (`zwannfrederick`); topic: adaptive inference lessons from running a 26B MoE on a 4 GB GPU. Live engagement not polled inside sandbox. |
| **DEV Community (`dev.to`) — Overview** | `PUBLISHED` | https://dev.to/zwannfrederick/building-an-open-source-llm-inference-engine-on-a-laptop-with-4-gb-of-vram-4fbn | Owner-verified URL (`zwannfrederick`); topic: building an open-source LLM inference engine on a 4 GB VRAM laptop. Live engagement not polled inside sandbox. |
| **Hacker News (`news.ycombinator.com`)** | `PUBLISHED` | https://news.ycombinator.com/item?id=51060326 | Owner-verified URL (item `51060326`). Live score/comments/moderation not polled inside sandbox. |
| **Hugging Face Forums — Memory / 47% Post** | `PUBLISHED` | https://discuss.huggingface.co/t/running-a-26b-moe-on-a-4gb-gpu-reducing-host-memory-usage-by-47-with-zwaan-inference/194459 | Owner-verified URL (topic `194459`); topic: reducing host memory usage by 47% on a 4 GB GPU with Zwaan Inference (prior RTX 3050 Ti `SM86` report). Live HTTP not fetched inside sandbox. |
| **Hugging Face Forums — Main Thread** | `PUBLISHED` *(live fetch `INACCESSIBLE` in sandbox)* | https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039 | Topic `194039` + replies `#2, #4, #6, #9, #12, #13, #14, #15, #17` cited in repo docs (`docs/benchmarks/methodology.md`, `nootxlm-matched-comparison-protocol.md`, `docs/research/ggml-fattn-fp16acc/README.md`). Prior sandbox `curl -sI` returned HTTP `403`. |
| **`v0.1.0` Stable Release Announcements** | `PENDING` | *(not published)* | Draft copy in [`docs/visibility-drafts/community-announcements.md`](../visibility-drafts/community-announcements.md). **Gated (`D-08`):** `v0.1.0` is not approved, tagged, or published. |

---

## 2. Verified GitHub Discussions Categories

| Category | Template Present | Purpose |
| --- | --- | --- |
| `hardware-reports` | `.github/DISCUSSION_TEMPLATE/hardware-reports.yml` | Voluntary anonymized `zwaan bench --share --hardware-only --markdown` and external GPU/OS reports |
| `performance-research` | `.github/DISCUSSION_TEMPLATE/performance-research.yml` | Controlled benchmark protocols (`nootxlm`, `BENNY-9.3`), methodology notes, regressions |
| `architecture-rfcs` | `.github/DISCUSSION_TEMPLATE/architecture-rfcs.yml` | Design proposals, C ABI v1 (`47/47`) and optional `libzwaan_native_ext` (`57/57`) discussions |
| `contributor-coordination` | `.github/DISCUSSION_TEMPLATE/contributor-coordination.yml` | Scoped contributor onboarding and task coordination ([`rust-contributor-tasks.md`](rust-contributor-tasks.md)) |
| `experimental-features` | `.github/DISCUSSION_TEMPLATE/experimental-features.yml` | Opt-in / `EXPERIMENTAL` features (`Q4_0` KV, `ZWAAN_CPU_REPACK`, `ZWAAN_PLE_CONT`, `ZWAAN_SPEC_MODE_AUTO`, `meta_controller_enabled`) |
| `roadmap` | *(none)* | Milestone tracking and Z-Reset maintenance-mode direction |
| `q-a` | *(none)* | General setup, troubleshooting, and usage questions |

---

## 3. Repository-Cited External Community Technical References

These community contributions are attributed in-repo strictly for technical provenance (not promotional reach):

- **Hugging Face `nootxlm` (`topic 194039` posts `#6`, `#12`, `#13`, `#14`):** Matched comparison protocol & run sheet included with explicit Apache-2.0 permission ([`docs/benchmarks/nootxlm-matched-comparison-protocol.md`](../benchmarks/nootxlm-matched-comparison-protocol.md)) and `D-11` observed-vs-enforced safety caveat.
- **Benny Labs (`topic 194039` posts `#2`, `#9`, `#15`, `#17` & [external HF post](https://huggingface.co/posts/bennylabs/641899361820795)):** `BENNY-9.3` state-reuse hit-rate profitability framing, batch-order permutation audit suggestion, and `fattn-mma-f16` `VKQ_C` experiment proposal.
- **`@Alias4D` (GitHub issue `#96`):** Windows `v0.1.0-beta.5` 32K `q4_0` report (referenced in `README.md` / `docs/releases/v0.1.0-draft.md`).

---

## 4. Reporting Guardrails & Owner Follow-Up Checklist

- **Zero fabricated metrics:** Do not record upvote counts, view counts, star counts, or replies unless directly observed and timestamped by the owner.
- **Hardware & substrate honesty:** External threads citing `26B MoE at 34 tok/s on a 4GB GPU` or `47%` host-memory reduction reflect prior RTX 3050 Ti `SM86` runs (strictly separate from independent Colab Tesla T4 `SM75` `COLAB_INDEPENDENT_HW` runs, `is_rtx_3050_ti: false`, `9.86 CU` cumulative F1, `0` active sessions). As of `f43162f`, the interim `pr33386` CPU patch has been **removed**, so the current codebase runs on **unmodified upstream GGML `1579b02` (`0` patches)** (historical `v0.1.0-beta.5` archives shipped `pr33386`).
- **Zero telemetry:** Keep all community hardware-report asks strictly voluntary and local-only ([`hardware-validation-program.md`](hardware-validation-program.md)).
- **Owner follow-ups:**
  1. Check live moderation/reply status on the 8 external URLs outside the sandbox when desired.
  2. Approve or hold [`docs/visibility-drafts/community-announcements.md`](../visibility-drafts/community-announcements.md) only after `v0.1.0` readiness gates clear.
