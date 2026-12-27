# Z10-Final Subsystem & C ABI Escalation RFC

Status: **Engineering assessment & Z11+ design proposal** (zero breaking changes made to `include/zwaan_engine.h`, `ZWAAN_ENGINE_ABI_VERSION = 1u`, `47/47` exported `zwaan_*` symbols frozen).

This document separates:
1. What is **implemented and empirically verified** in reusable GGML graph primitives on `sprint/z10f-arch-hybrid` (`zwaan_ssm_ops`, `zwaan_rwkv_ops`, `zwaan_encoder_ops`, `zwaan_arch_hybrid_desc`, `zwaan_recurrent_state`).
2. What requires **non-breaking internal runtime wiring** (`NativeWeightModel` / `Qwen2Runner`) versus **additive or breaking C ABI / subsystem additions** in Z11+.

---

## 1. Bidirectional Encoder, Embedding & Reranking (`bert`, `nomic-bert`, `jina-bert-v2`, `modern-bert`, `gritlm`)

- **Current status on `sprint/z10f-arch-hybrid`**:
  - Composable bidirectional (non-causal) GGML graph builder, learned `position_embd`, `token_type` embedding, per-head symmetric ALiBi bias (`jina-bert-v2`, `max_bias = 8.0`), NeoX RoPE + symmetric SWA (`modern-bert`), post-norm & pre-norm LayerNorm/RMSNorm, GeGLU / GeGLU-ERF / SwiGLU FFN, `GritLM` bidirectional override, and host pooling (`Mean`, `Cls`, `Last`) + L2 normalization are implemented and verified synthetically in `engine/src/zwaan_encoder_ops.cpp` (`tests/cpp/test_zwaan_arch_encoder_embed.cpp`).
- **Exact C ABI v1 gaps (why not exposed through `zwaan_engine.h` yet)**:
  1. **No embedding output API**: `zwaan_context_get_logits_view()` returns `[vocab_size]` LM-head logits only. Encoders lack an LM head and produce `[n_embd_out]` (or `[n_tokens, n_embd_out]`) hidden embeddings or reranker scalar scores (`cls.output`).
  2. **No pooling / normalization config**: `zwaan_context_params_t` has no `pooling_type` (`NONE`/`MEAN`/`CLS`/`LAST`/`RANK`), `l2_normalize`, or `attention_causal` flag.
  3. **No `token_type_ids` / padding `attention_mask` input**: `zwaan_batch_view_t` carries `tokens`, `positions`, `seq_ids`, and `logits_mask`, with no segment/type IDs for sentence-pair cross-encoders / rerankers.
  4. **No stateless encoder lifecycle**: Encoders allocate zero KV cache and zero recurrent state; current `Qwen2Runner` assumes KV or recurrent slots exist.
- **Recommended Z11+ additive ABI v1.x/v2 design**:
  - Add `zwaan_embedding_params_t` (with `struct_size`, `abi_version`, `pooling_type`, `l2_normalize`, `bidirectional`), optional `const uint8_t * token_type_ids` in a versioned `zwaan_encode_batch_t`, and `zwaan_context_get_embeddings_view(ctx, seq_id, &view)`.
  - Reuse `encoder::build_bidirectional_encoder_graph()` directly behind a KV-less `EncoderRunner`.

---

## 2. Encoder-Decoder Models (`t5`, `t5encoder`)

- **Current status**: `UNSUPPORTED` (not stubbed or name-registered).
- **Exact substrate & ABI gaps**:
  1. **Split encoder + decoder execution graph**: `t5` runs a bidirectional encoder stack once over source tokens, producing immutable cross-attention K/V memories (`enc_out`), then runs an autoregressive causal decoder stack whose cross-attention layers attend to `enc_out`.
  2. **Relative position bias buckets**: T5 uses learned relative attention bias buckets (`attn_rel_b.weight`) rather than RoPE or ALiBi.
  3. **Encoder-decoder state & rollback contract**: `zwaan_eval_prefill()` / `zwaan_eval_decode()` / `zwaan_kv_rollback()` assume a single monotonic token sequence per `seq_id`. T5 needs distinct encoder memory (`seq_id -> encoder_hidden_buf`) plus decoder self-KV and cross-KV lifecycle, rollback, and checkpointing.
  4. **`t5encoder` standalone**: Can share Z11's bidirectional encoder ABI above once T5 relative position bucket bias is added.
- **Recommended Z11+ design**:
  - New `zwaan_encdec_encode(ctx, seq_id, src_tokens, n_src)` producing owned cross-attention KV bound to `seq_id`, leaving `zwaan_eval_decode()` for autoregressive target decoding with cross-KV reuse.
  - Keep `t5` `UNSUPPORTED` until cross-KV transactional lifecycle and relative bucket bias ops exist and pass differential parity.

---

## 3. Multimodal Vision & Audio (`llava`, `qwen2vl`, `qwen25vl`, `qwen3vl`, `pixtral`, `gemma3`/`gemma4` `mmproj`, `minicpmv`, `internvl`, `moondream`, Meta `mllama`, Meta `chameleon`)

- **Current status**: `UNSUPPORTED` (fail-closed; zero stub handlers).
- **Exact substrate & ABI gaps**:
  1. **No secondary projector (`mmproj`) loader lifecycle**: Vision/audio models commonly split weights into a text GGUF plus a separate `mmproj-*.gguf` (CLIP/SigLIP/ViT/Conformer encoder). `zwaan_model_load()` accepts a single `const char * model_path`.
  2. **No image/audio/video tensor input ABI**: `zwaan_batch_view_t` accepts only `const zwaan_token_t * tokens` (`int32_t`). There is no API to pass raw RGB/patch tensors, PCM/mel spectrograms, spatial grid dimensions (`t, h, w` for M-RoPE / Qwen-VL), or mixed text+media token masks.
  3. **No Vision/Audio Encoder Compute Subsystem**: Requires 2D/3D patch convolution (`ggml_conv_2d` / `im2col_3d`), ViT/SigLIP non-causal patch attention, spatial merge/resampler/pixel-shuffle projectors, and optional dynamic-resolution tiling (`minicpmv`, `internvl`, `qwen25vl`).
  4. **Architecture-specific multimodal fusion hooks**:
     - `llava` / `pixtral` / `internvl` / `minicpmv` / `moondream` / `gemma3`+`gemma4` `mmproj`: soft-token embedding replacement at placeholder spans.
     - `qwen2vl` / `qwen25vl` / `qwen3vl`: 3D M-RoPE `(t, h, w)` position vectors per token (note: 4-section `IMRoPE` already exists internally for Qwen3.5/Qwen4 text, so the text side is closer!).
     - Meta `mllama`: cross-attention visual KV layers injected periodically into the text decoder (requires persistent cross-KV cache alongside self-KV cache, distinct from soft-token injection).
     - Meta `chameleon`: unified discrete VQ-image + text vocabulary with Swin/QK-norm image-token attention constraints and optional image output decoding.
  5. **Host-memory & VRAM admission**: Multimodal patch encoders add substantial temporary activation spikes and encoder weight residency that must be modeled in `estimate_native_memory()` and `ZwaanBufferPool` so 4 GB VRAM budgets fail-closed cleanly instead of OOMing mid-inference.
- **Recommended Z11+ design**:
  - Introduce a sidecar `zwaan_mm_context_t` (separate header `include/zwaan_mm.h` or ABI v2 bump) keeping text-only `zwaan_engine.h` minimal and ABI-stable:
    - `zwaan_mm_load(engine, mmproj_path, &mm_params, &mm_ctx)`
    - `zwaan_mm_encode_media(mm_ctx, media_desc, &media_embd)` (returns host/device embedding tensor + M-RoPE `(t, h, w)` spans or cross-attention KV handle)
    - `zwaan_eval_mixed_batch(ctx, mixed_batch_view)` accepting interleaved token IDs and pre-encoded media embeddings (plus cross-KV handle for `mllama`).
  - Zero `libmtmd` runtime dependency; implement vision/audio encoders purely on `libggml`.

---

## 4. BitNet Ternary Quantization Substrate Gap (`bitnet`)

- **Empirical finding against pinned `ggml` (`1579b0254527`)**:
  - **CPU backend (`ggml-cpu`)**: `GGML_TYPE_TQ1_0` (enum `34`, block `256`, `54 B`) and `GGML_TYPE_TQ2_0` (enum `35`, block `256`, `66 B`) **are implemented** (`ggml-cpu.c:410,416` with `vec_dot_tq1_0_q8_K` / `vec_dot_tq2_0_q8_K`, and `ops.cpp` `get_rows`/`mul_mat`). Verified in `engine/src/zwaan_quant_caps.cpp:69-70` and executed end-to-end on CPU through `zwaan_model_load` -> `Qwen2Runner` -> frozen 47-symbol C99 ABI (`tests/cpp/test_zwaan_hybrid_e2e.cpp`) as well as primitive unit tests (`tests/cpp/test_zwaan_arch_encoder_embed.cpp`).
  - **CUDA backend (`ggml-cuda`)**: Zero `TQ1_0` / `TQ2_0` matmul kernels exist in `ggml/src/ggml-cuda/` (verified by source scan). Running `TQ1_0`/`TQ2_0` weights with `n_gpu_layers > 0` or `gpu_dev != nullptr` **fails closed** (`Unsupported` in `zwaan_hybrid_weights.cpp` and `zwaan_qwen2_create.cpp`; `ggml_supports_ternary_type(type, on_gpu=true) == false`).
  - **`I2_S` format**: Microsoft `bitnet.cpp`'s custom `I2_S` quantization enum is **not** present in pinned upstream `ggml-1579b02`. Only `TQ1_0`/`TQ2_0` (and standard GGML types) exist.
  - **Activation nuance**: Upstream `llama.cpp-v240` `src/models/bitnet.cpp:116` uses `LLM_FFN_SILU` + `attn_sub_norm` + `ffn_sub_norm`, while HuggingFace `BitNet-b1.58-2B-4T` uses `ReLU²` (`sqr(relu(gate)) * up`). Both the primitive graph and Wave 3 runtime dispatch support both via `bitnet.use_relu_sqr` (default `false` matching `1579b02`).
- **Status**: **CPU `VERIFIED_SYNTHETIC` / CUDA `UNSUPPORTED` (overall `PARTIAL`)** — CPU KV-cached `TQ1_0` (SiLU) and `TQ2_0` (ReLU²) run end-to-end through the C99 ABI; real-model PPL gate (#37), CUDA ternary kernels, and `I2_S` remain open.

---

## 5. Non-ABI-Breaking Internal Runtime Integration Status (SSM / Hybrid / RWKV / BitNet)

- **Wired in Waves 2 & 3 via `engine/src/zwaan_hybrid_weights.cpp` + `engine/src/zwaan_hybrid_dispatch.cpp` (15 families, frozen 47-symbol C99 ABI v1, zero duplicated runners)**:
  - Wave 2 pure-recurrent zero-KV (`has_kv_ == false`): `mamba`, `mamba2`, `rwkv6`, `rwkv7` (`rwkv7` fail-closed unless `(wkv_head_size % 64) == 0`).
  - Wave 2 dual-store hybrid (`kv_` + `recr_`, or metadata-driven zero-KV when every layer has `kv_source_at(il) == -2` such as `nemotron_h_moe`): `jamba`, `falcon-h1`, `nemotron_h`, `nemotron_h_moe`, `granitehybrid`, `lfm2`, `lfm2moe`.
  - Wave 3 additions: `rwkv6qwen2` (`ggml_gated_linear_attn` + RMSNorm + SwiGLU MLP, zero-KV), `arwkv7` (WKV7 + RMSNorm + SwiGLU MLP, zero-KV, preserves `wkv_head_size % 64 == 0` guard), `plamo2` (Mamba1-variant w/ `ssm_group_count == 0`, `B/C/dt` RMSNorm, `ggml_swiglu_split`, fused `attn_qkv`/2D `attn_{q,k}_norm`/RoPE, sandwich norms, fused `ffn_up` SwiGLU), and `bitnet` (CPU-only `TQ1_0`/`TQ2_0` KV-cached autoregressive dispatch; CUDA fail-closed `Unsupported`).
  - Current honest status: **`VERIFIED_SYNTHETIC`** end-to-end through `zwaan_model_load` -> `Qwen2Runner` -> C99 ABI (`tests/cpp/test_zwaan_hybrid_e2e.cpp`). Zero real local GGUFs exist for these families, so none are claimed `VERIFIED_REAL_MODEL`. Non-quantized F16/F32 Standard attention is enforced on hybrid attention layers (quantized KV fails closed `Unsupported`).
- **Remaining fail-closed / deferred**:
  - `kimi-linear` (`PARTIAL`): `Kda` + NoPE `MlaAttention` needs asymmetric K/V cache widths (`kv_lora_rank + rope_dim` vs `kv_lora_rank`), 3D/4D `ssm_conv1d_{q,k,v}`, `ssm_a` `[1, n_head]`, distinct from symmetric `NativeKvCache` slabs and `deepseek2` absorbed MLA; no local GGUF.
  - `lfm3` (`UNSUPPORTED`): `src/models/lfm3.cpp` requires `llama_memory_hybrid_iswa` (ShortConv + mixed full/SWA attention + per-layer `rope_freqs` + `wqkv_gate` sigmoid gate + optional sandwich norms + non-causal `decision` mode); no local GGUF.
  - `minimax-01` / `minimax-m1` (`UNSUPPORTED`): `src/models/minimax-01.cpp` requires Lightning Attention with custom per-chunk `llm_graph_input_la` inputs (`inp_slopes`, `inp_q_decay`, `inp_k_decay`, `inp_diag_decay`) and recurrent KV state absent from pinned `ggml-1579b02`.
  - Bidirectional encoders (`bert`, `nomic-bert`, `jina-bert-v2`, `modern-bert`, `gritlm`): C ABI v1 gaps (§1).

---

## 6. Looped-Block & Next-Gen Experimental Families (`inkling2-loop`, issue #55)

- **Hyper-Connections (`build_hc_mix` / `build_hc_combine`)**: Already implemented as reusable primitives in `engine/src/zwaan_hybrid_ops.cpp` and exercised on `qwen4exp`.
- **Looped Transformer Blocks (`inkling2-loop`)**: Verified from pinned reference `llama.cpp-v240/src/models/inkling2-loop.cpp`: physical weights are shared across `n_passes` over `[core_start, core_end)`, while each logical pass expands to a **distinct KV and conv cache slot** (`n_slot = n_phys + (n_passes - 1) * (core_end - core_start)`), plus low-rank `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` and `msg_query` gating tensors and `attn_res_block_size` residual banks.
- **Status**: **`UNSUPPORTED`** — requires virtual-slot KV/recurrent mapping (`logical_slot -> physical_weight_layer`) and loop-controller tensors in `NativeWeightModel`/`Qwen2Runner` before honest registration. No stub added.

---

## 7. Pinned GGML Substrate Guard & Additional Inventory Families

- **Pinned `ggml_rwkv_wkv7` AVX-512 alignment constraint (`ops.cpp:12054,12068`)**: Under AVX-512 (`GGML_F32_STEP = 64`), `ggml_compute_forward_rwkv_wkv7_f32` lacks a tail guard for `wkv_head_size % 64 != 0` and overflows the state tensor buffer if `head_size < 64` (empirically hit with `head_size = 16` in `test_zwaan_arch_hybrid_ssm`). `rwkv::extract_rwkv_config()` and `rwkv::build_rwkv7_time_mix()` fail-closed unless `(wkv_head_size % 64) == 0` for both `rwkv7` and `arwkv7`.
- **Wave 3 resolution of prior inventory candidates (`arch-inventory` #36)**:
  - Moved to `VERIFIED_SYNTHETIC` through C99 ABI: `plamo2`, `rwkv6qwen2`, `arwkv7`, and `bitnet` (CPU `TQ1_0`/`TQ2_0` only; CUDA remains `UNSUPPORTED`).
  - Remaining inventory families are cataloged explicitly in the **Owner Decision Packet** below (§8).

---

## 8. Owner Decision Packet (Z11+ Scope & Frozen ABI v1 Escalations)

Zero breaking changes were made to `include/zwaan_engine.h` (`ZWAAN_ENGINE_ABI_VERSION = 1u`, `47/47` symbols frozen). Every remaining `PARTIAL` or `UNSUPPORTED` hybrid/encoder/multimodal/encoder-decoder/looped/diffusion/speculative architecture is listed below with its pinned upstream reference (`scratch/llama.cpp-v240/src/models/`) and required owner decision.

| Decision ID | Scope / Subsystem | Exact Registry IDs (Status) | Pinned Upstream Reference | Concrete ABI v1 / Substrate Blocker | Recommended Option |
| --- | --- | --- | --- | --- | --- |
| **`D-ABI-1`** | Bidirectional Encoders, Embeddings & Rerankers | `bert`, `modern-bert`, `nomic-bert`, `jina-bert-v2`, `gritlm` (`PARTIAL`, primitives verified); `nomic-bert-moe`, `jina-bert-v3`, `neo-bert`, `eurobert`, `gemma-embedding`, `gemma-embedding2`, `llama-embed`, `pangu-embedded`, `t5encoder` (`UNSUPPORTED`) | `bert.cpp`, `modern-bert.cpp`, `nomic-bert.cpp`, `nomic-bert-moe.cpp`, `jina-bert-v2.cpp`, `jina-bert-v3.cpp`, `neo-bert.cpp`, `eurobert.cpp`, `gemma-embedding.cpp`, `gemma-embedding2.cpp`, `llama-embed.cpp`, `pangu-embed.cpp`, `t5encoder.cpp` (`gritlm`: not in `1579b02`) | `zwaan_engine.h` exposes LM-head `[vocab_size]` logits only (`zwaan_context_get_logits_view`); no `pooling_type`, `l2_normalize`, `token_type_ids`, padding mask, or KV-less `EncoderRunner` lifecycle. `jina-bert-v3` adds task LoRA; `t5encoder` adds relative bucket bias; `nomic-bert-moe` adds MoE routing. | **Approve additive Z11 ABI** (`zwaan_embedding_params_t`, `zwaan_encode_batch_t`, `zwaan_context_get_embeddings_view`) reusing `zwaan_encoder_ops.cpp`; defer `jina-bert-v3`/`t5encoder` to phase 2. |
| **`D-ABI-2`** | Multimodal Vision / Audio / OCR & `mmproj` | `gemma3n`, `mllama`, `chameleon`, `llava`, `qwen2vl`, `qwen3vl`, `qwen3vlmoe`, `pixtral`, `minicpmv`, `internvl`, `moondream`, `clip-mmproj`, `cogvlm`, `hunyuan_vl`, `deepseek2-ocr`, `paddleocr` (all `UNSUPPORTED`) | `gemma3n.cpp`, `chameleon.cpp`, `qwen2vl.cpp`, `qwen3vl.cpp`, `qwen3vlmoe.cpp`, `clip.cpp`, `cogvlm.cpp`, `hunyuan-vl.cpp`, `deepseek2ocr.cpp`, `paddleocr.cpp`, `tools/mtmd/models/{llava,pixtral,minicpmv}.cpp` (`mllama`/`moondream`/`internvl`: not in `1579b02`) | `zwaan_model_load()` accepts one GGUF (no `mmproj` sidecar); `zwaan_batch_view_t` accepts `int32_t` tokens only (no image/audio/video tensors or `(t,h,w)` M-RoPE spans); no ViT/SigLIP/Conformer encoder or 4 GB VRAM budget admission. `mllama` needs persistent cross-KV; `gemma3n` adds AltUp/Laurel/MatFormer + multi-layer PLE; `chameleon` adds VQ image tokens. | **Approve separate `include/zwaan_mm.h`** sidecar ABI in Z11+ (keeping `zwaan_engine.h` text-only); zero `libmtmd` dep. Keep all 16 fail-closed until real GGUFs + 4 GB VRAM admission exist. |
| **`D-ABI-3`** | Encoder-Decoder Split Graph | `t5` (`UNSUPPORTED`) | `t5.cpp` | Requires dual bidirectional-encoder + causal-decoder execution, immutable `seq_id -> encoder_hidden` cross-KV memory, rollback/checkpoint semantics spanning self-KV + cross-KV, and relative position bucket bias (`attn_rel_b.weight`). | **Defer unless seq2seq is requested**; if approved, add `zwaan_encdec_encode(ctx, seq_id, src_tokens, n_src)` in Z11+ rather than bending `zwaan_eval_prefill()`. |
| **`D-SUB-4`** | Looped, Draft/Speculative, Diffusion, Linear-Hybrid & Ternary GPU | `kimi-linear` (`PARTIAL`); `kimi-k3`, `kimi-k31`, `lfm3`, `minimax-01`, `minimax-m1`, `inkling2`, `inkling2_loop`, `gemma4-assistant`, `eagle3` (sidecar), `dream`, `llada`, `llada-moe`, `rnd1` (`UNSUPPORTED`); `bitnet` CUDA/`I2_S`/`#37` PPL (`PARTIAL`) | `kimi-linear.cpp`, `kimi-k3.cpp`, `kimi-k31.cpp`, `lfm3.cpp`, `minimax-01.cpp`, `inkling2.cpp`, `inkling2-loop.cpp`, `gemma4-assistant.cpp`, `eagle3.cpp`, `dream.cpp`, `llada.cpp`, `llada-moe.cpp`, `rnd1.cpp`, `bitnet.cpp` (`minimax-m1`: not in `1579b02`) | (a) `kimi-linear`/`kimi-k3`/`kimi-k31`: asymmetric NoPE MLA KV widths (`kv_lora_rank + rope_dim` vs `kv_lora_rank`), 3D/4D `ssm_conv1d_{q,k,v}`, `ssm_a` `[1,n_head]` + sparse indexer; no local GGUF. (b) `lfm3`: `llama_memory_hybrid_iswa` + per-layer `rope_freqs` + `wqkv_gate` + sandwich norms + non-causal `decision` mode; no local GGUF. (c) `minimax-01`/`m1`: Lightning Attention needs custom `llm_graph_input_la` inputs (`inp_slopes`, `inp_q_decay`, `inp_k_decay`, `inp_diag_decay`), absent from `ggml-1579b02`. (d) `inkling2`/`inkling2_loop`: ShortConv + rel-pos bias + SiTU + QK clip + virtual-slot loop KV expansion (`n_slot = n_phys + (n_passes-1)*(core_end-core_start)`) + loop controllers. (e) `gemma4-assistant`/`eagle3`: draft/MTP hidden-state input/output speculative sidecar contract outside `zwaan_engine.h`. (f) `dream`/`llada`/`llada-moe`/`rnd1`: non-autoregressive masked diffusion (bidirectional iterative remasking loop incompatible with causal `zwaan_eval_decode()`). (g) `bitnet`: pinned `ggml-cuda 1579b02` lacks `TQ1_0`/`TQ2_0` matmul kernels; `I2_S` absent; real BitNet GGUF PPL gate (#37) pending. | **Keep fail-closed** in Z10-Final. Authorize targeted Z11+ items only when real GGUFs + cooling-cleared GPU hardware exist: prioritize `kimi-linear`/`lfm3` only after real GGUFs arrive; treat `bitnet` CUDA as a `ggml` substrate upgrade decision; keep masked diffusion (`dream`/`llada`/`rnd1`) in a separate non-causal runner API if ever requested. |

> Note: Dense/MoE catalog entries (`gemma4-moe`, `qwen4exp`, and remaining dense/MoE `UNSUPPORTED` entries in `compatibility-registry.json`) are owned by `arch-dense` and excluded from this hybrid/subsystem packet.


