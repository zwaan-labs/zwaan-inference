# Zwaan Inference Z10-Final — Architecture Discovery & Expansion Plan

> **Canonical Source of Truth:** [`compatibility-registry.json`](compatibility-registry.json) (`zwaan.compat_registry.v1`, rev `2026-12-28`)
> **JSON Schema:** [`compatibility-registry.schema.json`](compatibility-registry.schema.json)
> **Baseline Commit:** `0f5fc9d81063004ca28bd060529245e03fd58dbb` (historical initial snapshot `e5c3b3f97e4716f85dccf45314a1054b13dc6be1`) · **Pinned Upstream Ref:** `ggml-org/llama.cpp` / GGML `1579b02545274244eb159d204218d8dfab37baf0` (**unmodified, `0` patches**; `pr33386` removed in `f43162f`)
> **C ABI Contract:** Core `ZWAAN_ENGINE_ABI_VERSION = 1u` (`47/47` frozen `T zwaan_*` exports in `include/zwaan_engine.h`, `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`) + **`57/57` additive ext ABI** (`zwaan_encode.h:8`, `zwaan_encdec.h:10`, `zwaan_diffusion.h:8`, `zwaan_mm.h:11`, `zwaan_spec.h:20`).
> **Honesty Rule:** Every status uses strictly the 7 canonical labels (`VERIFIED_REAL_MODEL`, `VERIFIED_SYNTHETIC`, `IMPLEMENTED_UNVERIFIED`, `PARTIAL`, `HARDWARE_BLOCKED`, `ACCESS_BLOCKED`, `UNSUPPORTED`). Zero name-only registrations or stub runners.

## 1. Registry Summary (`e5c3b3f` -> `600500b` -> Wave 4C `0f5fc9d`)

> **Wave 4C Reconciliation (`0f5fc9d`, rev `2026-12-28`):** **`VERIFIED_REAL_MODEL: 45`** (`+11`: `bert`, `nomic-bert`, `jina-bert-v2`, `modern-bert` [`cosine_sim=0.99276699`], `gemma-embedding`, `t5`, `qwen2vl`, `bitnet` [CPU `I2_S->TQ2_0`, GPU fail-closed], `mobilellm`, `lfm3`, `qwen4exp` [SM75 `Qwen4-35B-A3B` + real `blk.40` `NativeMtpDrafter` `15/15 rc=0`, default-OFF opt-in]), **`VERIFIED_SYNTHETIC: 112`** (`+48`: ZERO-ABI `13`, D-SUB-4 `7`, ext `12`, MM sidecar `15`, `gemma4-assistant` `1`; `dflash2` & `eagle3` drafters also `VERIFIED_SYNTHETIC`), **`PARTIAL: 2`** (`gemma4-moe`, `plamo2` — see [`z10f-unsupported-partial-grouping.md`](z10f-unsupported-partial-grouping.md)), **`UNSUPPORTED: 0`**. Total: **`159`** (`33` primitives: `29` real, `4` synth; `44` `ggml_type` enums). Substrate adds Engram/async-IO joint 3-tier budgeter (`6b9ba72`) and heterogeneous `ExpertCache` (`06ec6c2`, `8045408`, `63e1fc6`). Unmodified GGML `1579b02` (`0` patches). All Colab Tesla T4 SM75 evidence is `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`).

> **Post-Wave-2 Refresh (`600500b`, rev `2026-12-27`):** `VERIFIED_REAL_MODEL: 7` (`qwen35` SM75 promoted via Colab T4 C2), `VERIFIED_SYNTHETIC: 65` (`12` existing + `30` `arch-dense` dense + `12` `arch-dense` MoE incl. `llama4` + `11` `arch-hybrid` E2E SSM/ShortConv/hybrid/RWKV — all CPU synthetic fixtures, GPU SM86/SM75 kernels remain `IMPLEMENTED_UNVERIFIED`), `PARTIAL: 10` (`gemma4-moe`, `qwen4exp`, plus `8` primitive-only fail-closed entries: `kimi-linear`, `rwkv6qwen2`, `bitnet`, `bert`, `nomic-bert`, `jina-bert-v2`, `modern-bert`, `gritlm`), `UNSUPPORTED: 77`. Total: **`159`** (`0` `gguf_arch` mismatches vs `1579b02`). See [`compatibility-registry.json`](compatibility-registry.json) for authoritative per-cell statuses and Colab T4 SM75 (`is_rtx_3050_ti: false`) evidence refs.

| Metric | Baseline (`e5c3b3f`) | Post-Wave-2 (`600500b`) | Details |
| --- | ---: | ---: | --- |
| Canonical architecture entries | **159** | **159** | Target families, Meta extras, multimodal, encoders, and upstream `1579b02` GGUF archs |
| Reusable primitives | **33** | **33** | `11` promoted to `VERIFIED_SYNTHETIC`, `2` to `PARTIAL` (`ternary_subln`, `bidi_encoder_pool`) |
| Pinned `ggml_type` enums (`0..43`) | **44** | **44** | `13` `VERIFIED_REAL_MODEL` on disk, `6` synth CPU+SM86, `2` synth CPU-only (`TQ1_0`/`TQ2_0`), `6` `IMPLEMENTED_UNVERIFIED`, `17` `UNSUPPORTED` |
| Runnable native `ArchKind`s | **21** | **74** | `7` `VERIFIED_REAL_MODEL`, `2` `PARTIAL` (`gemma4-moe`, `qwen4exp`), `65` `VERIFIED_SYNTHETIC` |
| Total `UNSUPPORTED` catalog entries | **138** | **77** | `8` additional primitive-only entries moved to `PARTIAL` |

### Baseline Status Distribution (`e5c3b3f`, historical snapshot)

- `VERIFIED_REAL_MODEL`: **7** (`qwen2`, `qwen3`, `llama` [SmolLM2-135M only], `gemma3`, `olmoe`, `gemma4-dense`, `qwen35`)
- `PARTIAL`: **2** (`gemma4-moe` [CPU verified, SM86 partial/thermal], `qwen4exp` [`pp=64` verified, `pp>2048` hardware-blocked >=48 GiB RAM])
- `VERIFIED_SYNTHETIC`: **12** (`llama-moe`, `qwen2moe`, `qwen3moe`, `gemma2`, `olmo2` [incl. OLMo 3], `qwen35moe`, `qwen3next`, `phi3`, `phimoe`, `mistral3`, `gpt-oss` [non-MXFP4], `deepseek2` MLA)
- `IMPLEMENTED_UNVERIFIED`: **0** (top-level; per-backend SM75/template cells tracked individually)
- `HARDWARE_BLOCKED`: **0** (top-level; physical Metal/Vulkan/ROCm backend cells and `qwen4exp pp>2048` flagged per cell)
- `ACCESS_BLOCKED`: **0**
- `UNSUPPORTED`: **138**

### Key Upstream Discovery Findings (Do NOT Duplicate Runners!)

Marketing names routinely map to shared GGUF `general.architecture` identifiers verified directly in `scratch/llama.cpp-v240/conversion/*.py` and `src/llama-arch.cpp`:

- **`llama`** covers Llama 1/2/3/3.1/3.2/3.3, SmolLM/SmolLM2, Mistral v0.1–0.3, Mixtral (`llama-moe`), InternLM 3, Yi/Yi-1.5, Bielik (Mistral/Llama/Qwen3 variants), Aquila, DeepSeek-R1-Distill-Llama, and Llama-3.1-Nemotron.
- **`olmo2`** covers both OLMo 2 and **OLMo 3** (`Olmo3ForCausalLM`).
- **`qwen35` / `qwen35moe`** cover Qwen 3.5 **and Qwen 3.6** (`model_type: "qwen3_5"` / `"qwen3_5_moe"`).
- **`deepseek2`** covers DeepSeek V2/V2.5/V3/V3.1/R1/Coder-V2, **Kimi K2/K2.5** (`KimiK25ForConditionalGeneration`), and **GLM-4.5-Air-Lite** (`Glm4MoeLiteForCausalLM`).
- **`mamba`** covers both Mamba 1 and **FalconMamba** (`FalconMambaForCausalLM`).
- **`granitehybrid`** covers Granite 4 Hybrid and **Bamba** (`BambaForCausalLM`).
- **`gemma3` / `gemma2`** cover **MedGemma** variants.
- **`mistral3`** covers Ministral 3, Mistral Small 3/3.1, Mistral Large 3, Devstral, and Magistral.
- **`glm4moe`** covers GLM-4.5, GLM-4.5-Air, GLM-4.6, and Solar-Open-100B.
- **`phi3`** covers Phi-3, Phi-3.5, and Phi-4 dense.
- **Spelling bug spotted in `engine/src/zwaan_arch_desc.cpp:279`:** Fail-closed check uses `"nemotron-h"` (hyphen) while `llama-arch.cpp:105` defines `"nemotron_h"` (underscore) and `"nemotron_h_moe"`. Fix during `arch-hybrid` wiring.

## 2. Track A — `arch-dense` (64 Entries: Dense, Attn, MoE, MLA, Meta Llama 4)

All targets remain strictly inside frozen C ABI v1 (`47` symbols) via reusable primitives — modularize descriptor tables under `engine/src/zwaan_arch_catalog_*.cpp` (`<800L` per file).

| Wave | Priority | Exact Primitives to Add / Reuse | Exact GGUF `general.architecture` IDs |
| --- | --- | --- | --- |
| **A1** | **P0** | `chunked_local_attn`, `nope_irope`, L2 QK-norm, `attn_temp_scale`, sigmoid post-top-k MoE + shared exp | `llama4` (Scout 17B-16E / Maverick 17B-128E / Behemoth preview) |
| **A1** | **P0** | `mla_latent_kv`, `moe_grouped_topk` (`exp_probs_b`, sigmoid gating enhancements) | `deepseek2` (DeepSeek V3/V3.1/R1 & Kimi K2 enhancements over existing synthetic baseline) |
| **A2** | **P1** | `norm_layernorm`, `learned_pos_embd`, `ffn_nongated_gelu_relu2`, `parallel_attn_ffn` | `phi2`, `gpt2`, `gptneox` (Pythia), `falcon`, `starcoder`, `starcoder2`, `stablelm`, `command-r` (Aya 23/Expanse) |
| **A2** | **P1** | `alibi_pos` | `baichuan` (13B ALiBi + 7B RoPE), `mpt`, `bloom`, (then P2: `jais`, `refact`) |
| **A2** | **P1** | `nope_irope`, `model_scaling` (embd/attn/resid/logit multipliers) | `smollm3`, `granite`, `granitemoe`, `cohere2` (Command-A), `exaone4`, `seed_oss`, `apertus` |
| **A2** | **P1** | `sandwich_post_norm` + fused `ffn_up` + biased sigmoid MoE | `glm4`, `glm4moe` (GLM-4.5), `internlm2`, `exaone` (3/3.5) |
| **A3** | **P2** | Reuse A1/A2 primitives (catalog + tensor mapping + synthetic tests) | `mobilellm` (check weight sharing vs `llama`), `gemma` (v1), `olmo` (v1), `chatglm`, `cohere2moe`, `deepseek` (V1), `minimax-m2`, `nemotron`, `hunyuan-dense`, `hunyuan-moe`, `dbrx`, `grok`, `arctic`, `bailingmoe`, `bailingmoe2`, `codeshell`, `refact`, `mellum`, `exaone-moe`, `xverse`, `orion`, `plamo`, `jais`, `jais2`, `openelm`, `step35`, `ernie4_5`, `ernie4_5-moe`, `minicpm`, `minicpm3` (MLA), `mimo2` |
| **A4** | **P3** | Reuse A1/A2 primitives if time permits | `granite_swa`, `qwen` (v1), `afmoe`, `arcee`, `smallthinker`, `dots1`, `grovemoe`, `deci`, `plamo3` |

**Note on `SafeTensors` (`zwaan_safetensors_loader.cpp`):** Preserve strict read-only header/container loading and fail-closed dtype guards (no silent quant degradation). Record `safetensors_model_types` parity without creating a duplicate runtime weight engine.

## 3. Track B — `arch-hybrid` (29 Entries: SSM, Hybrid, RWKV, BitNet, Encoders)

All recurrent/SSM/ShortConv/RWKV architectures **must** integrate with `RecurrentStateStore` (O(1) per-seq bytes, atomic commit, mid-prefill rollback, checkpoint seal/restore, FNV-1a layout digest, and `estimate_native_memory`).

| Wave | Priority | Exact Primitives to Add / Reuse | Exact GGUF `general.architecture` IDs |
| --- | --- | --- | --- |
| **B1** | **P0** | `ssm_mamba_ssd` (causal Conv1D + selective scan / SSD + group norm) | `mamba` (incl. `FalconMamba`), `mamba2` |
| **B1** | **P0** | `hybrid_attn_recurrent` + `ssm_mamba_ssd` + `moe_routed` + `ffn_nongated_gelu_relu2` | `jamba`, `falcon-h1`, `nemotron_h` *(fix underscore!)*, `granitehybrid` (Granite 4 / Bamba), (P1: `nemotron_h_moe`, `plamo2`) |
| **B1** | **P0** | `shortconv_lfm` (depthwise causal ShortConv state) | `lfm2` (LFM2/2.5 dense), (P1: `lfm2moe`) |
| **B1** | **P0** | `rwkv_wkv` (WKV6/WKV7 matrix state + token-shift) | `rwkv6`, `rwkv7`, (P2: `rwkv6qwen2`, `arwkv7`) |
| **B2** | **P1** | `deltanet_gated` + `mla_latent_kv` | `kimi-linear` (KDA + MLA + MoE) |
| **B2** | **P1** | `ternary_subln` (`TQ1_0`/`TQ2_0` CPU-only probe + sub-norm + ReLU²) | `bitnet` *(verify CPU-only; keep CUDA `UNSUPPORTED` until CUDA ternary kernel exists; `#37` PPL gate required before promotion)* |
| **B2** | **P1/P2** | `bidi_encoder_pool` (non-causal attn + CLS/mean pooling) | `bert`, `modern-bert`, `nomic-bert`, `jina-bert-v2` (P1); `nomic-bert-moe`, `jina-bert-v3`, `neo-bert`, `eurobert`, `gemma-embedding`, `gemma-embedding2`, `llama-embed`, `t5encoder` (P2) *(escalate to RFC if pooling output cannot fit frozen 47-symbol ABI cleanly!)* |
| **B3** | **P2** | Lightning linear attention hybrid | `minimax-01` *(or escalate if memory/state model diverges)* |

## 4. ABI / Subsystem Escalation (32 Entries) — Do NOT Sneak Into C ABI v1

These require new subsystems, dual-lifecycle graphs, or C ABI v2 extensions beyond `ZWAAN_ENGINE_ABI_VERSION = 1u` (`47` symbols). `arch-hybrid` documents exact RFC designs in `docs/architecture/z10f-subsystem-abi-escalations.md`:

- **Multimodal Vision / Audio / OCR (`13` entries):** `clip-mmproj` (`gemma3`/`gemma4` mmproj on disk), `llava`, `qwen2vl` (incl. Qwen2.5-VL), `qwen3vl`, `qwen3vlmoe`, `pixtral`, `minicpmv`, `internvl`, `moondream`, `mllama` (Llama 3.2 Vision — absent in `1579b02`), `chameleon` (early-fusion VQ-VAE), `cogvlm`, `hunyuan_vl`, `deepseek2-ocr`, `paddleocr` — requires multimodal tensor/image input API, ViT/audio encoder graph, 3D M-RoPE / cross-attention.
- **Encoder-Decoder & Dual-Mode (`2` entries):** `t5` (encoder + cross-attention decoder lifecycle), `gritlm` (per-request causal vs bidirectional mask + pooling).
- **MatFormer / AltUp / Multi-Layer PLE (`1` entry):** `gemma3n`.
- **MTP Speculative Draft Sidecars (`1` entry):** `gemma4-assistant` (`eagle3`/`dflash` similar).
- **Frontier Combined MLA + SparseIdx + HC + SSM (`9` entries):** `deepseek32`, `deepseek4`, `deepseek41`, `glm-dsa` (GLM-5), `glm5-next`, `kimi-k3`, `kimi-k31`, `bailingmoe3`, `mistral-large4`, `minimax-m3`, plus `minimax-m1` (absent in `1579b02`).
- **Looped / Non-RoPE Rel-Bias (`2` entries):** `inkling2`, `inkling2_loop`.

## 5. Deferred (`14` Entries, P3)

Low-priority, stubbed, niche, or non-autoregressive diffusion architectures kept explicitly `UNSUPPORTED` in Z10-Final: `gptj`, `graniteswitch`, `hy_v3`, `hy_v4`, `hy_v4_flash`, `nanbeige`, `maincoder`, `lfm3`, `pangu-embedded`, `mistral4` (6L stub in `1579b02`), and diffusion LMs (`dream`, `llada`, `llada-moe`, `rnd1`).

## 6. Verification & Registry Refresh Workflow

1. Run `python3 tools/validation/generate_compat_docs.py --validate-only` and `--self-test` after any registry edit.
2. Run `python3 -m pytest -q tests/test_compatibility_registry.py`.
3. Once `arch-dense`, `arch-hybrid`, and `colab-val` complete and integrate, `arch-inventory` refreshes `docs/architecture/compatibility-registry.json` **strictly from verified test logs** (never promoting synthetic to real-model) and `docs-community` injects updated tables via `generate_compat_docs.py --mode readme --target README.md` and `--mode full --out-markdown ...`.
4. Drift detection in CI: `python3 tools/validation/generate_compat_docs.py --mode readme --target README.md --check`.
