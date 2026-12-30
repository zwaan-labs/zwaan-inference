# Visibility Drafts — Community Announcements & Positioning

> **DRAFTS ONLY — DO NOT PUBLISH** without explicit maintainer approval.
>
> For published pre-release updates, check [GitHub Discussions — Announcements](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/announcements).

---

## 1. Positioning Guardrails

- **Only claim what was physically measured:**
  - Dense comparisons cover `Qwen2.5-0.5B-Instruct` on RTX 3050 Ti (`4 GB`, SM 8.6) vs. unmodified `llama.cpp 1579b02` only.
  - MoE comparisons shown on the landing page cover `Gemma-4-26B` and `Qwen4-35B-A3B` on Colab Tesla T4 (`16 GB`, SM 7.5) vs. `1579b02`.
- **Be upfront about trade-offs and gaps:**
  - First-call warm prefill trails `1579b02` on `Qwen2.5-0.5B`; cold prefill trails due to lazy CPU `token_embd` mmap faulting, though combined cold `load + TTFT` is `4.0%` lower (`1,508.2` vs. `1,571.1 ms`).
  - `Q4_0` KV cache is experimental (`f16` is default).
  - Unmodified GGML `1579b02` (`0` patches) replaces earlier interim patch builds.
  - Windows CUDA and macOS Metal packages are compile-only CI. Physical Mac, AMD ROCm/HIP, Vulkan compute, Linux ARM64 prebuilt wheels, NVIDIA Blackwell, and physical multi-GPU remain unverified.
  - **GLM Tier-B/C** (`v0.1.1-alpha.1`) is opt-in experimental and default-OFF (`enable_glm_elastic=true` or `ZWAAN_GLM_ELASTIC=1`), verified on Tesla T4 only, with no performance or VRAM-saving gain claimed (`driver_vram_returned_bytes = 0`, `+46.0 MiB` peak at `n_ctx=512`, `-10.3%` committed tok/s on the OLMoE probe).
  - **QST (Split-Tier Co-Execution)** is research-only (`NO-GO`) and excluded from the engine due to a confirmed CUDA `Q8_1` / CPU `Q8_K` mismatch.
- **Keep hardware changes separate from software gains:** Never attribute laptop power-profile or cooling changes to engine optimizations.
- **Credit contributors plainly:** `nootxlm` (matched benchmark protocol and resource-safety framing), Benny Labs, Shifu (`project-zero`), `MrDiyaRoy`, and `@Alias4D`.

---

## 2. Channel Drafts (`v0.1.1-alpha.1` / `v0.1.0-beta.6` Era)

### Hugging Face Community Post
- **Angle:** Running GGUF models natively over unmodified GGML without `libllama`, keeping `f16` KV as the safe default (`Q4_0` KV labeled experimental), and separating real-model verification (`45` CPU / `43` SM 7.5 / `7` SM 8.6 architectures across `56` recorded checkpoints) from synthetic tests in the `159`-entry registry. Link [Performance & Benchmarks](../benchmarks/README.md) and [`v0.1.1-alpha.1`](../releases/v0.1.1-alpha.1.md).

### Hacker News (`Show HN` / Follow-Up)
- **Title:** `Zwaan Inference: Hardware-adaptive GGUF engine in Rust, C++, and CUDA (zero libllama)`
- **Draft copy:** Lead with engineering trade-offs, not hype: why constrained 4–8 GB GPUs expose allocator, PCIe, and thermal limits; why Zwaan runs directly over unmodified GGML `1579b02` (`0` patches) with explicit admission refusal before load; why `Q4_0` KV and GLM Tier-B/C stay off by default; and why QST stays out (`NO-GO`). Invite hardware reports via `zwaan bench --share --hardware-only --markdown` (local-only, zero telemetry). Link [README](../../README.md) and [`v0.1.1-alpha.1`](../releases/v0.1.1-alpha.1.md).

### Reddit (`r/LocalLLaMA` / `r/rust`)
- **Angle:** Clear summary of what works on Linux `x86_64` CPU + NVIDIA SM 7.5/8.6, why `pip install --pre "zwaan-inference[cuda]==0.1.1a1"` pulls a disjoint CUDA plugin without bundling proprietary NVIDIA binaries inside Apache-2.0 wheels, and honest disclosure of compile-only/untested platforms (Windows CUDA, macOS Metal, ROCm, Vulkan, Blackwell, physical multi-GPU).

### DEV.to / Engineering Blog Outline
1. Why sampled telemetry is not proof of a continuously enforced memory floor (credit: `nootxlm`).
2. Running `Gemma-4-26B` and `Qwen4-35B-A3B` on constrained VRAM with transparent warm vs. cold methodology.
3. Moving off custom GGML patches to unmodified `1579b02` (`0` patches) behind a frozen C99 ABI.
4. Why we disclose negative results (GLM probe trade-offs, `Q4_0` KV quality loss, QST `NO-GO`).

### LinkedIn Post
- **Angle:** *Free Engine, Paid Expertise* — Apache-2.0 open-source engineering update focused on reproducible hardware-isolated benchmarks, honest limitations, and supply-chain transparency (`NOTICE`, `REUSE.toml`, CycloneDX/SPDX SBOM).

---

## 3. Future `v0.1.2` Stable Draft *(Not Approved or Published)*

> `v0.1.2` is the planned first stable release (not yet tagged or published). `v0.1.0-alpha.2` remains the intentional normal-release historical baseline on GitHub Releases until `v0.1.2` becomes `/releases/latest`. Keep placeholders until a maintainer signs off on the final stable envelope.

- **Core story:** Hardware-adaptive native GGUF inference over unmodified GGML `1579b02` (zero `libllama`, zero `libgomp`, zero Python runtime dependencies, Apache-2.0 core).
- **Required disclosures at release time:**
  - Separate **Physically Verified** platforms (`Linux x86_64 CPU`, tested `SM 7.5` / `SM 8.6` GPUs, plus any newly verified silicon prior to cut) from **Hosted CI** (`Windows CPU`, `macOS arm64/x86_64 CPU`), **Compile-Only** (`Windows CUDA 12.8`, `macOS Metal`, `L4/A100`, `ROCm/HIP`), and **`NOT TESTED` / Unsupported** targets (physical Mac, Vulkan compute, Linux ARM64 prebuilt wheels, NVIDIA Blackwell, physical multi-GPU).
  - Keep experimental opt-in features (GLM Tier-B/C, `Q4_0` KV, `ZWAAN_CPU_REPACK`, `ZWAAN_EXPERT_CACHE_MODE`, optional C ABI speculative decoding) clearly marked default-OFF.
  - Keep QST listed as research-only (`NO-GO`).
  - Fill in final checksums and hardware verification links only after release approval: `[PENDING: final release notes and SHA-256 checksums]`.
- See [Release Strategy](../roadmap/release-strategy-v3.md), [`v0.1.x` Finalization](../architecture/v01x-finalization/README.md), and historical [`docs/releases/v0.1.0-draft.md`](../releases/v0.1.0-draft.md).
