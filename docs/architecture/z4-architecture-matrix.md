# Zwaan Inference — Architecture Capability Matrix (v1, Z4.1)

> **Version:** `1.0` (`2026-12-20`)
> **Baseline:** `v0.1.0-alpha.5` (`515e696ffa1ed76e3ea50c9af7d093b3770349a8`), pinned GGML substrate `1579b02545274244eb159d204218d8dfab37baf0`
> **Branch:** `sprint/z4-native-architectures`
> **Policy:** No family is marked supported from a single synthetic fixture or partial metadata parse. Unsupported features fail closed at validation time. Zero `libllama` in native execution.

## 1. Status Legend

| Status | Meaning |
| --- | --- |
| `VERIFIED_NATIVE` | Implemented in `libzwaan_native_runtime`, differential-tested against pinned `llama.cpp` (`1579b02`) on real GGUF weights and verified across required gates. |
| `IMPLEMENTED_SYNTHETIC` | Implemented in `libzwaan_native_runtime` and verified on synthetic GGUF fixtures matching upstream tensor layouts; real-model GGUF verification pending fixture availability. |
| `VALIDATED_REJECT` | Explicitly recognized in metadata/validator and rejected cleanly with diagnostic (no silent acceptance or fallback). |
| `Z4.2_PLANNED` | Hybrid recurrent / SSM / DeltaNet / RWKV state execution milestone. |
| `Z4.3_PLANNED` | Native layer-major MoE streaming (P3 double-buffered DMA + S1/K1 KV tiers for 26–35B MoE on 4 GB VRAM). |
| `FUTURE_RESEARCH` | Specialized format/kernel/attention mechanism (MLA, MXFP4, ternary/BitNet, multimodal vision/audio encoders). |

## 2. Reusable Component Primitives in Pinned GGML Substrate (`1579b02`)

Verified directly in `ggml/include/ggml.h`:

| Component | GGML Primitive(s) | Status in Substrate |
| --- | --- | --- |
| RMSNorm / LayerNorm | `ggml_rms_norm`, `ggml_norm` | Available (CPU + CUDA) |
| RoPE (Normal / NeoX / M-RoPE / proportional) | `ggml_rope_ext` | Available (CPU + CUDA) |
| GQA / MQA / MHA Attention | `ggml_flash_attn_ext`, `ggml_mul_mat + ggml_soft_max_ext` | Available (`fattn-mma-f16` FP16 `VKQ_C` caveat tracked in `#35`) |
| Attention Sinks / Bias | `ggml_flash_attn_ext_set_sinks`, `ggml_flash_attn_ext_set_bias` | Available |
| Gated Activations | `ggml_swiglu{_split,_oai,_clamp}`, `ggml_geglu{_split,_erf,_quick}`, `ggml_reglu{_split}` | Available |
| Routed MoE MatMul | `ggml_mul_mat_id`, `ggml_mul_mat_id_ext` | Available (MMQ `initcheck` `ids` branch tracked in `#36`) |
| SSM / Mamba | `ggml_ssm_conv`, `ggml_ssm_scan` | Available (not yet wired to native state cache) |
| Gated DeltaNet | `ggml_gated_delta_net_ext` | Available (not yet wired to native state cache) |
| RWKV v6 / v7 | `ggml_rwkv_wkv6`, `ggml_rwkv_wkv7` | Available (not yet wired to native state cache) |
| Logit Softcapping | `ggml_scale` + `ggml_tanh` + `ggml_scale` | Available |

## 3. Priority Model Families Matrix

Every row reflects actual pinned upstream model definitions in `src/models/*.cpp` (`1579b02`) and inspected GGUF headers where present locally.

### 3.1 Initial Priority Families

| Family | Variant / GGUF `general.architecture` | Key Architectural Traits (Verified) | Upstream Ref (`1579b02`) | Zwaan Z4.1 Status | Local / Public Fixture | Priority & Deps |
| --- | --- | --- | --- | --- | --- | --- |
| **Qwen** | `qwen2` (dense) | RMSNorm, NeoX RoPE, GQA, QKV/O bias opt, SwiGLU, tied/untied | `qwen2.cpp` | `VERIFIED_NATIVE` (`qwen2.5-0.5b-instruct-q4_0` CPU+SM86 `0.000e+00`) | `qwen2.5-0.5b-instruct-{fp16,q4_0,q4_k_m}.gguf` (local) | P0 — baseline |
| **Qwen** | `qwen3` (dense) | RMSNorm, NeoX RoPE, GQA, per-head Q/K RMSNorm, SwiGLU | `qwen3.cpp` (159L) | `VERIFIED_NATIVE` (`Qwen3-0.6B-Q4_0` SM86 FA+STD `0.000e+00`, CPU `16/16` tok `4.28e-1`*) | `Qwen3-0.6B-Q4_0.gguf` (downloaded local) | P0 — Q/K norm reuse |
| **Qwen** | `qwen2moe` | `qwen2` + routed SwiGLU MoE (`norm_w=false`) + sigmoid-gated shared expert | `qwen2moe.cpp` (183L) | `IMPLEMENTED_SYNTHETIC` | Public: `Qwen1.5-MoE-A2.7B` | P1 — MoE foundation |
| **Qwen** | `qwen3moe` | `qwen3` + routed SwiGLU MoE (`norm_w=true`), no shared expert | `qwen3moe.cpp` (165L) | `IMPLEMENTED_SYNTHETIC` | Public: `Qwen3-30B-A3B` | P1 — MoE + Q/K norm |
| **Qwen** | `qwen35`, `qwen35moe`, `qwen4exp` (hybrid) | 3:1 DeltaNet + Full Attn, hyper-connections, sparse indexer, KV compress, N-gram PLE, M-RoPE, shared+routed MoE (256e/top-8) | `qwen35*.cpp`, `qwen4exp.cpp` (1621L) | `VALIDATED_REJECT` -> `Z4.2_PLANNED` + `Z4.3_PLANNED` | `Qwen4-35B-A3B-Q4_K_M` (3-shard local GGUF inspected) | P1 (Z4.2/Z4.3) — recurrent state + P3 streaming |
| **Llama** | `llama` (dense: Llama 1/2/3/3.1/3.2, Mistral 7B v0.1-v0.3) | RMSNorm, Normal RoPE, MHA/GQA/MQA, SwiGLU, opt bias, opt linear RoPE scaling, opt SWA | `llama.cpp` (232L) | `VERIFIED_NATIVE` (`SmolLM2-135M-Instruct-Q4_0` CPU+SM86 `0.000e+00`; single variant only) | `SmolLM2-135M-Instruct-Q4_0.gguf` (downloaded local) | P0 — highest adoption |
| **Llama** | `llama` (MoE: Mixtral 8x7B/8x22B, Granite MoE) | `llama` + routed SwiGLU MoE (`norm_w=true`), opt shared expert (`n_ff_shexp > 0`) | `llama.cpp` lines 78–200 | `IMPLEMENTED_SYNTHETIC` | Public: `Mixtral-8x7B` | P1 — shares MoE core |
| **Llama** | `llama4` (MoE) | SWA/global, Q/K L2 norm, `weight_before_ffn`, sigmoid router after top-k, shared expert | `llama4.cpp` (260L) | `VALIDATED_REJECT` -> next Z4.x | Large (109B+) | P2 — depends on MoE + SWA |
| **Mistral** | `llama` (Mistral 7B / Mixtral), `mistral3` (dense/MoE), `mistral4` | `llama` uses standard GGUF layout w/ opt SWA; `mistral3` adds MoE/vision/YaRN variants; `mistral4` stub (6L in `1579b02`) | `llama.cpp`, `mistral3.cpp` (275L), `mistral4.cpp` (6L) | `llama` dense/MoE: `IMPLEMENTED_SYNTHETIC`; `mistral3`/`mistral4`: `VALIDATED_REJECT` | Public: `Mistral-7B-v0.3`, `Ministral-3B` | P0 (`llama`), P2 (`mistral3`) |
| **Gemma** | `gemma`, `gemma2`, `gemma3` (dense) | `sqrt(n_embd)` embd scale, GeGLU, post-attn & post-FFN RMSNorm, attn/final softcap, SWA local/global (5:1 in Gemma3), Q/K RMSNorm (Gemma3), `gemma`/`gemma3` SPM/BPE vocab | `gemma.cpp` (130L), `gemma2.cpp` (164L), `gemma3.cpp` (202L) | `gemma3`: `VERIFIED_NATIVE` (`gemma-3-270m-it-Q4_0` CPU+SM86 FA/STD `0.000e+00`); `gemma2`: `IMPLEMENTED_SYNTHETIC` (`0.000e+00` vs `1579b02`) | `gemma-3-270m-it-Q4_0.gguf` (downloaded local) | P0 — shared SWA/GeGLU/softcap |
| **Gemma** | `gemma4` (dense: E4B / E2B / 12B / 31B) | Local/global SWA (5:1), hetero `head_dim` (`256` SWA / `512` global), `shared_kv_layers` (18/42), proportional `rope_freqs`, Q/K RMSNorm + V unscaled RMSNorm, `attn_scale=1.0`, `layer_output_scale`, PLE (`per_layer_tok_embd`), `final_logit_softcapping=30.0`, `tokenizer.ggml.model=gemma4` | `gemma4.cpp` (744L) | `FOUNDATION_READY` / `VALIDATED_REJECT` until PLE + hetero KV + gemma4 tokenizer pass differential oracle | `gemma-4-E4B-it-Q4_K_M.gguf` (4.7G local GGUF inspected) | P1 — high local relevance |
| **Gemma** | `gemma4` (MoE: 26B-A4B) | `gemma4` + parallel dense GeGLU MLP + routed GeGLU MoE (`128` exp, fused `gate_up_exps`, `down_exps.scale`, router `ffn_gate_inp.scale` on `attn_out`, `pre_ffw_norm_2`, `post_ffw_norm_1/2`) | `gemma4.cpp` lines 383–452 | `VALIDATED_REJECT` -> `Z4.3_PLANNED` | `gemma-4-26B_q4_0-it.gguf` (14G local GGUF inspected) | P1 (Z4.3) — 26B on 4 GB target |
| **DeepSeek** | `deepseek`, `deepseek2`, `deepseek32`, `deepseek4` | V1: Llama-like dense. V2/V3/R1: **MLA** (`kv_lora_rank`, compressed KV latent), decoupled RoPE, routed + shared experts, sigmoid + bias + group top-k routing | `deepseek2.cpp` (703L) | `VALIDATED_REJECT` -> `FUTURE_RESEARCH` (MLA) | Public: `DeepSeek-V2-Lite` (16B) | P2 — needs MLA KV + group top-k |
| **GPT-OSS** | `openai-moe` | SWA + global, **attention sinks** (`ggml_flash_attn_ext_set_sinks`), `ggml_swiglu_oai`, **MXFP4** expert weights (GGML type 39) | `openai-moe.cpp` (161L) | `VALIDATED_REJECT` -> `FUTURE_RESEARCH` (MXFP4 + sinks + SwiGLU-OAI) | Public: `gpt-oss-20b` | P2 — track MXFP4 explicitly |

### 3.2 Additional Priority Families

| Family | GGUF Arch | Key Architectural Traits (Verified in `1579b02`) | Upstream Ref | Zwaan Status | Priority & Deps |
| --- | --- | --- | --- | --- | --- |
| **Phi** | `phi2`, `phi3`, `phimoe` | `phi3`: fused QKV/gate_up, LongRoPE (`rope_long`/`rope_short`), opt SWA; `phimoe`: MoE + SWA | `phi3.cpp` (183L), `phimoe.cpp` (55L) | `VALIDATED_REJECT` | P2 — needs LongRoPE + fused QKV/gate_up |
| **GLM** | `glm4`, `glm4-moe`, `glm-dsa`, `glm5-next` | `glm4`: post-norms + partial RoPE; `glm4-moe`: Q/K norm + sigmoid MoE + shared exp | `glm4.cpp` (170L), `glm4-moe.cpp` (413L) | `VALIDATED_REJECT` | P2 — reuse post-norm + partial RoPE |
| **MiniMax** | `minimax-01`, `minimax-m2`, `minimax-m3` | `minimax-m2`: Q/K norm + sigmoid MoE w/ bias + partial RoPE | `minimax-m2.cpp` (157L) | `VALIDATED_REJECT` | P2 — reuse Q/K norm + biased MoE |
| **Kimi** | `kimi-linear`, `kimi-k3`, `kimi-k31` | Hybrid linear attention + **MLA** (`kv_lora`) + NoPE + MoE | `kimi-linear.cpp` (558L) | `VALIDATED_REJECT` -> `Z4.2_PLANNED` + MLA | P3 — needs MLA + linear attn state |
| **OLMo** | `olmo`, `olmo2`, `olmoe` | `olmo2`: post-norm sandwich, full-width Q/K RMSNorm, SWA opt; `olmoe`: Normal RoPE, full-width Q/K RMSNorm, SwiGLU MoE (`norm_w=false`) | `olmo2.cpp` (209L), `olmoe.cpp` (162L) | `olmo2` & `olmoe`: `IMPLEMENTED_SYNTHETIC` | P1 — zero extra ops beyond Q/K norm + post-norm |
| **Falcon** | `falcon`, `falcon-h1` | `falcon`: LayerNorm, parallel attn/FFN, Alibi/RoPE; `falcon-h1`: hybrid Mamba2 + Attn | `falcon.cpp` (150L), `falcon-h1.cpp` (212L) | `VALIDATED_REJECT` (`falcon-h1` -> `Z4.2_PLANNED`) | P2/P3 — parallel residual / SSM hybrid |
| **Granite** (discovered) | `granite`, `granite-moe`, `granite-hybrid` | Scaled embeddings/attn/residual, Llama-like tensors + shared expert MoE / hybrid Mamba | `granite*.cpp` | `VALIDATED_REJECT` | P2 — small config extension over Llama |
| **Cohere2** (discovered) | `cohere2`, `cohere2moe` | Parallel residual, sliding window + global, logit scaling | `cohere2*.cpp` | `VALIDATED_REJECT` | P2 |
| **Nemotron-H / Jamba / LFM2** (discovered) | `nemotron-h*`, `jamba`, `lfm2*` | Hybrid SSM/Mamba/ShortConv + Attn + MoE | `nemotron-h*.cpp`, `jamba.cpp`, `lfm2*.cpp` | `VALIDATED_REJECT` -> `Z4.2_PLANNED` | P3 — shares Z4.2 recurrent cache |
| **InternLM2 / StarCoder2 / ExaOne4** (discovered) | `internlm2`, `starcoder2`, `exaone4` | Dense RMSNorm/LayerNorm variants (StarCoder2 uses LayerNorm + GELU) | `*.cpp` | `VALIDATED_REJECT` | P3 |

### 3.3 Research & Future Coverage

| Domain | Upstream Ref (`1579b02`) | Required Capabilities | Zwaan Milestone |
| --- | --- | --- | --- |
| **BitNet / Ternary** (`bitnet`, `Q1_0`/`TQ1_0`/`TQ2_0`) | `bitnet.cpp` (152L) | Sub-norm RMSNorm, `ReLU²` FFN, ternary quantization kernels, multi-chunk PPL gate | `Z8` (`#37`, no implicit lossy LM-head quant) |
| **Mamba / State-Space** (`mamba`, `mamba2`, `jamba`) | `mamba.cpp`, `mamba2.cpp`, `jamba.cpp` | `ggml_ssm_conv` + `ggml_ssm_scan`, O(1) per-seq F32 conv/SSM state, atomic hybrid restore | `Z4.2` (`#27`) |
| **RWKV / Recurrent** (`rwkv6`, `rwkv7`, `arwkv7`, `rwkv6qwen2`) | `rwkv6.cpp`, `rwkv7.cpp` | `ggml_rwkv_wkv6`/`wkv7`, token-shift + WKV matrix state, state-boundary validation | `Z4.2` (`#27`) |
| **Multimodal** (Vision/Audio: `clip`, `mmproj-*`, `qwen2vl`/`qwen3vl`, `gemma4` vision) | `clip.cpp`, `qwen3vl*.cpp` | Separate projector/encoder graph, M-RoPE 2D/3D positions, bidirectional image-token masks | Post-Z4 / dedicated RFC |

## 4. Dependency-Ordered Expansion Plan (Post-Z4.1)

1. **Z4.1 (this sprint):** Shared metadata-driven foundation (`ModelArchDesc`, `LayerWeights`, `zwaan_arch_ops`, `StateCompatDescriptor`) + `qwen2` (refactored/preserved), `llama` (dense + SWA + MoE), `qwen3` (dense + MoE), `qwen2moe`, `olmo2`, `olmoe`, `gemma2`/`gemma3` (dense w/ SWA/softcap/post-norm/Q-K norm).
2. **Z4.1b (real-model expansion, next PR):**
   - Add SentencePiece / `gemma4` tokenizer parity (`zwaan_tokenizer.cpp`) and validate against `ggml-vocab-gemma-4.gguf` / `ggml-vocab-llama-spm.gguf`.
   - Add heterogeneous per-layer KV (`key_length_swa`, `shared_kv_layers`) + PLE (`per_layer_tok_embd`) to execute real `gemma-4-E4B-it-Q4_K_M.gguf` natively on CPU and partial GPU.
   - Run real-model differential suites for `Llama-3.2-1B`, `Qwen3-0.6B`, and `Gemma-3-270M/1B` against pinned `llama.cpp` (`1579b02`).
3. **Z4.2 — Hybrid & Recurrent State Execution (`#27`):**
   - Implement `RecurrentStateCache` (O(1) per-sequence F32 conv + SSM/DeltaNet/WKV buffers) decoupled from KV cache.
   - Enforce atomic `(attention KV + conv state + recurrent state)` snapshot, fork, migration, and rollback using `StateCompatDescriptor`.
   - Wire `ggml_gated_delta_net_ext`, `ggml_ssm_conv`/`ggml_ssm_scan`, `ggml_rwkv_wkv6`/`7` for `qwen35`, `qwen4exp`, `mamba`, `rwkv7`, `jamba`.
   - Run Benny Labs empirical token-by-token reuse-boundary sweeps (never hardcode `784`).
4. **Z4.3 — Native Layer-Major MoE Streaming & S1/K1 Tiers (`#28`):**
   - Port verified double-buffered P3 DMA (`Q4_0`/`Q4_K` unrepack path) and layer-major prefill scheduler into `libzwaan_native_runtime` without `libllama`.
   - Target real `gemma-4-26B_q4_0-it.gguf` and `Qwen4-35B-A3B-Q4_K_M` on 4 GB VRAM (`RTX 3050 Ti`) with tight-RAM swap-pressure gates.
   - **Important:** 26–35B MoE on 4 GB VRAM is **NOT achieved in Z4.1**.
5. **Specialized Features (Z5–Z8):**
   - **MLA** (`deepseek2`/`kimi-linear`): compressed latent KV cache (`kv_lora_rank`) + decoupled RoPE.
   - **MXFP4 + Sinks + SwiGLU-OAI** (`openai-moe` / `gpt-oss`): native MXFP4 dispatch check + CUDA/CPU kernel verification.
   - **LongRoPE / Partial RoPE** (`phi3`, `glm4`, `qwen4exp`).
   - **Tile-aligned KV & Targeted FP32 Accum** (`#35`, Z6 research).
   - **Persistent State Serialization** (Z7, `#31` — frozen only after Z4.2 schema stabilizes).
   - **BitNet / Ternary & Packed KV** (Z8, `#32`, `#37`).

## 5. Z4.2 & Z4.3 Explicit Prerequisites

### Z4.2 Prerequisites (Hybrid & Recurrent)
- `RecurrentStateSchema` embedded in `ModelArchDesc` and `StateCompatDescriptor` (implemented in Z4.1 header).
- Per-layer heterogeneous layer-kind dispatch (`FullAttn`, `SwaAttn`, `RecurrentDeltaNet`, `RecurrentSsm`, `RecurrentRwkv`).
- Atomic multi-store rollback/fork/cancel transaction across KV + recurrent + conv buffers.
- Differential golden traces from pinned `llama.cpp` (`1579b02`) for a small hybrid fixture + `Qwen4-35B-A3B`.

### Z4.3 Prerequisites (Native Layer-Major MoE Streaming)
- Verified `zwaan_moe_ffn` routed + shared + parallel dense MLP execution (Z4.1 foundation).
- Per-layer expert tensor registry (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, `ffn_gate_up_exps`, `down_exps.scale`) with host-pinned staging buffers and async CUDA copy stream synchronization.
- Re-verification of `mmq.cu` `initcheck` on MoE `ids` branch (`#36`).
- Tight-RAM swap-pressure regression gate before enabling P3 defaults.

## 6. Real-Model Verification Evidence (Z4.1, `2026-12-20`)

Measured with `tools/validation/z4_arch_verify.cpp` against pinned `llama.cpp` (`1579b02`), `n_ctx=512`, `n_gen=16`, prompt `"The capital of France is"` (tokenized by pinned reference). **Hardware:** CPU `i5-11300H`, CUDA `RTX 3050 Ti` (`SM86`, `4 GB`). **Colab Tesla T4 (`SM75`):** `NOT TESTED` in Z4.1.

| Model Variant | Arch Kind | Backend / Attn | Load (ms) | TTFT (ms) | Prefill tok/s | Decode tok/s | VRAM Δ (MiB) | KV (MiB) | `max_abs` vs `1579b02` | Greedy Match | Paged vs Contig |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-0.5b-instruct-q4_0` | `qwen2_dense` | CPU / STD | 22.85 | 33.85 | 147.69 | 60.59 | 0 | 6.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `qwen2.5-0.5b-instruct-q4_0` | `qwen2_dense` | SM86 / FA | 153.07 | 34.39 | 145.39 | 273.23 | 350 | 6.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `SmolLM2-135M-Instruct-Q4_0` | `llama_dense` | CPU / STD | 10.57 | 15.61 | 320.29 | 177.98 | 0 | 11.25 | `0.000e+00` | `16/16` | `0.000e+00` |
| `SmolLM2-135M-Instruct-Q4_0` | `llama_dense` | SM86 / FA | 52.00 | 38.98 | 128.28 | 482.74 | 102 | 11.25 | `0.000e+00` | `16/16` | `0.000e+00` |
| `Qwen3-0.6B-Q4_0` | `qwen3_dense` | CPU / STD | 28.89 | 45.38 | 110.18 | 44.47 | 0 | 56.0 | `4.279e-01`* | `16/16` | `0.000e+00` |
| `Qwen3-0.6B-Q4_0` | `qwen3_dense` | SM86 / FA | 173.80 | 40.73 | 122.76 | 263.32 | 424 | 56.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `Qwen3-0.6B-Q4_0` | `qwen3_dense` | SM86 / STD | — | — | — | 186.31 | — | 56.0 | `0.000e+00` | `16/16` | `3.756e-01`† |
| `gemma-3-270m-it-Q4_0` | `gemma3_dense` | CPU / STD | 25.32 | 19.67 | 305.02 | 93.78 | 0 | 9.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `gemma-3-270m-it-Q4_0` | `gemma3_dense` | SM86 / FA | 112.27 | 37.96 | 158.07 | 379.83 | 244 | 9.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `gemma-3-270m-it-Q4_0` | `gemma3_dense` | SM86 / STD | 113.49 | 33.44 | 179.42 | 308.55 | 244 | 9.0 | `0.000e+00` | `16/16` | `1.086e+00`† |

- \*`Qwen3-0.6B-Q4_0` CPU STD/FA vs `llama.cpp` shows `4.14–4.28e-01` logit drift (`16/16` greedy match on STD, `first_div_step=13` on FA) while BOTH SM86 FA and SM86 STD are **`0.000e+00` bit-exact** (consistent with CPU `Q4_0` repack vs raw mmap dot-product order difference; needs explicit `--no-repack` A/B confirmation before claiming CPU bit-exactness for `Qwen3-0.6B`).
- †GPU Standard attention paged-vs-contig uses different `n_kv` slab capacities (`active_kv_pad`), triggering inherited cuBLAS reduction-order drift (same class documented in Z0.1); GPU FlashAttention paged-vs-contig is **`0.000e+00`** across all 4 real models.
- **Root-cause bug caught during real-model verification:** `gemma-3-270m-it-Q4_0.gguf` omits `gemma3.rope.freq_base_swa`. Fixing the default from `freq_base` (`1e6`) to `10000.0f` (matching `llama-hparams.h:171`) collapsed `max_abs` from `3.985` / `first_div=10` to **`0.000e+00` / `16/16` exact** on both CPU and SM86.
- **Note:** Native tokenizer parity for `gemma3`/`llama` SentencePiece vocabularies is NOT yet claimed in Z4.1 (tracked for Z4.1b).
- **Important scope note:** Verification of `SmolLM2-135M`, `Qwen3-0.6B`, and `gemma-3-270m` does NOT imply full family support across all sizes, quantizations, or MoE/hybrid variants.
