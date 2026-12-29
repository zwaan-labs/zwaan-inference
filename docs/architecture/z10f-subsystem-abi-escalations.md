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

## 8. Owner Decision Proposal (`D-ABI-1`, `D-ABI-2`, `D-ABI-3`, `D-SUB-4`)

Zero breaking changes have been made to `include/zwaan_engine.h` (`ZWAAN_ENGINE_ABI_VERSION = 1u`, `47/47` symbols frozen). Real-model Tesla T4 SM75 closure (`docs/measurements/z10f-colab-sm75/closure-recheck/`, `COLAB_INDEPENDENT_HW`) verified `falcon-h1`, `rwkv6`, `rwkv7`, `mamba`, `mamba2`, `lfm2`, and `granitehybrid` end-to-end on SM75 GPU + Xeon CPU (`33/34 OK`), while `plamo2` verified `CPU_ONLY_OK` (Wave A1 adds missing `GGML_PREC_F32` on `kq` + contiguous `rms_norm`/`set_rows` inputs pending Wave B SM75 GPU recheck).

This proposal does **not** automatically defer any decision below. Each item offers three explicit owner-selectable timing tracks:
- **`Pre-v0.1.0`** — expand scope before tagging `v0.1.0` (delays RC release; adds real-model validation & cross-OS ABI surface work).
- **`v0.2.0 additive minor`** — ship `v0.1.0` on frozen 47-symbol ABI v1, then deliver additive backward-compatible APIs/headers in `v0.2.0` (zero breaking changes to existing callers).
- **`Deferred`** — keep fail-closed indefinitely until real checkpoints, hardware, or product demand justify investment.

### Summary Matrix

| Decision ID | Scope | Exact Registry IDs (Status) | Upstream Ref (`llama.cpp-v240/src/`) | ABI Impact | Est. Cost |
| --- | --- | --- | --- | --- | --- |
| **`D-ABI-1`** | Bidirectional Encoders, Embeddings & Rerankers | `PARTIAL`: `bert`, `modern-bert`, `nomic-bert`, `jina-bert-v2`, `gritlm`; `UNSUPPORTED`: `nomic-bert-moe`, `jina-bert-v3`, `neo-bert`, `eurobert`, `gemma-embedding`, `gemma-embedding2`, `llama-embed`, `t5encoder` | `models/{bert,modern-bert,nomic-bert,nomic-bert-moe,jina-bert-v2,jina-bert-v3,neo-bert,eurobert,gemma-embedding,gemma-embedding2,llama-embed,t5encoder}.cpp` (`gritlm`: not in `1579b02`) | Additive optional symbols (keeps 47/47 v1 intact) | Medium: `6–9` files, `~700–1,100 LOC` |
| **`D-ABI-2`** | Multimodal Vision / Audio / OCR & `mmproj` | `UNSUPPORTED` (`16`): `gemma3n`, `mllama`, `chameleon`, `llava`, `qwen2vl`, `qwen3vl`, `qwen3vlmoe`, `pixtral`, `minicpmv`, `internvl`, `moondream`, `clip-mmproj`, `cogvlm`, `hunyuan_vl`, `deepseek2-ocr`, `paddleocr` | `models/{gemma3n,chameleon,qwen2vl,qwen3vl,qwen3vlmoe,clip,cogvlm,hunyuan-vl,deepseek2ocr,paddleocr}.cpp`, `tools/mtmd/models/{llava,pixtral,minicpmv}.cpp` (`mllama`/`moondream`/`internvl`: not in `1579b02`) | New sidecar header `include/zwaan_mm.h` (keeps `zwaan_engine.h` text-only) | High: `12–18` files, `~2,500–4,500 LOC` |
| **`D-ABI-3`** | Encoder-Decoder Split Graph | `UNSUPPORTED` (`1`): `t5` | `models/t5.cpp` | Additive optional `zwaan_encdec_*` symbols (or separate `include/zwaan_encdec.h`) | Medium-High: `7–10` files, `~900–1,400 LOC` |
| **`D-SUB-4`** | Linear-Hybrid, Looped, Speculative/Draft, Diffusion & Ternary GPU | `PARTIAL`: `kimi-linear`, `bitnet` (CUDA/`I2_S`/`#37`); `UNSUPPORTED`: `kimi-k3`, `kimi-k31`, `lfm3`, `minimax-01`, `minimax-m1`, `inkling2`, `inkling2_loop`, `gemma4-assistant`, `dream`, `llada`, `llada-moe`, `rnd1` (plus `eagle3` sidecar) | `models/{kimi-linear,kimi-k3,kimi-k31,lfm3,minimax-01,inkling2,inkling2-loop,gemma4-assistant,eagle3,dream,llada,llada-moe,rnd1,bitnet}.cpp` (`minimax-m1`: not in `1579b02`) | Mostly internal/substrate (`kimi-*`, `lfm3`, `bitnet` CUDA); additive sidecar API for `eagle3`/`gemma4-assistant` & non-causal diffusion | Medium to Very High (per sub-family, see §8.4) |

> Other registry entries outside this packet: `plamo2` (`PARTIAL`, Wave A1 fix pending SM75 GPU recheck), `gemma4-moe`/`qwen4exp` (`PARTIAL`, owned by `arch-dense`), and remaining dense/MoE `UNSUPPORTED` entries (`mobilellm`, `gptj`, `graniteswitch`, `glm-dsa`, `deepseek32`, `deepseek4`, `deepseek41`, `minimax-m3`, `hy_v4`, `hy_v4_flash`, `bailingmoe3`, `mistral4`, `mistral-large4`, `glm5-next`) tracked by `arch-dense`.

---

### 8.1 `D-ABI-1` — Bidirectional Encoders, Embeddings & Rerankers

- **Proposed Design (additive optional v1.x symbols; zero `libllama`/`libgomp`):**
  ```c
  typedef enum zwaan_pooling_type {
      ZWAAN_POOLING_NONE = 0, ZWAAN_POOLING_MEAN = 1,
      ZWAAN_POOLING_CLS  = 2, ZWAAN_POOLING_LAST = 3, ZWAAN_POOLING_RANK = 4
  } zwaan_pooling_type_t;

  typedef struct zwaan_embedding_params {
      uint32_t struct_size;
      uint32_t abi_version;      /* ZWAAN_ENGINE_ABI_VERSION (1u) */
      uint32_t pooling_type;     /* zwaan_pooling_type_t */
      bool     l2_normalize;
      bool     bidirectional;    /* false => causal (GritLM gen mode) */
      uint8_t  _pad[2];
  } zwaan_embedding_params_t;

  typedef struct zwaan_encode_batch {
      uint32_t               struct_size;
      uint32_t               abi_version;
      const zwaan_token_t *  tokens;
      const zwaan_pos_t *    positions;
      const zwaan_seq_id_t * seq_ids;        /* NULL => all seq 0 */
      const uint8_t *        token_type_ids; /* NULL => all 0 (sentence pair) */
      const uint8_t *        attn_mask;      /* NULL => no padding mask */
      size_t                 n_tokens;
  } zwaan_encode_batch_t;

  typedef struct zwaan_embedding_view {
      uint32_t      struct_size;
      uint32_t      abi_version;
      const float * data;       /* borrowed host ptr owned by ctx; NEVER free */
      int32_t       n_rows;     /* n_seqs when pooled, n_tokens when NONE */
      int32_t       n_embd;     /* 1 when ZWAAN_POOLING_RANK */
      uint64_t      generation;
  } zwaan_embedding_view_t;

  ZWAAN_API zwaan_status_t zwaan_encode_context_create(
      zwaan_model_t * model, const zwaan_context_params_t * cp,
      const zwaan_embedding_params_t * ep, zwaan_context_t ** out_ctx);
  ZWAAN_API zwaan_status_t zwaan_eval_encode(
      zwaan_context_t * ctx, const zwaan_encode_batch_t * batch);
  ZWAAN_API zwaan_status_t zwaan_context_get_embeddings_view(
      zwaan_context_t * ctx, zwaan_seq_id_t seq_id, zwaan_embedding_view_t * out_view);
  ```
  Backed internally by a KV-less `EncoderRunner` wrapping the already-tested `encoder::build_bidirectional_encoder_graph()` (`engine/src/zwaan_encoder_ops.cpp`). Phase 1 covers the 5 already-primitive-verified families + `neo-bert`/`eurobert`/`llama-embed`/`gemma-embedding*`; Phase 2 adds `nomic-bert-moe` (MoE routing), `jina-bert-v3` (task LoRA), and `t5encoder` (relative bucket bias).
- **Implementation Cost:** `6–9` files (`zwaan_encoder_runner.{h,cpp}`, `zwaan_native_abi_encode.cpp`, `zwaan_engine.h`, `rust/crates/zwaan-core/src/ffi.rs`, `zwaan/_ffi.py`, `test_zwaan_arch_encoder_embed.cpp`), **`~700–1,100 LOC`**. Tests: C99 ABI test extension, `bge-small`/`nomic-embed-text` parity test (`cos >= 0.999` vs `llama.cpp`), `zwaand` `/v1/embeddings` HTTP test. Prerequisites: 1–2 un-gated `<500 MiB` BERT/Nomic/ModernBERT GGUFs. Risk: **Low–Medium** (graph primitive already passes `40/0`).
- **Compatibility Implications:** 100% binary backward-compatible with all 47 existing v1 symbols (`50` exported symbols total, or place in optional `include/zwaan_encode.h` to keep `zwaan_engine.h` literally 47/47). Rust FFI and Python `ctypes` require additive bindings only (nullable/optional lookup if absent). Zero KV-cache memory overhead; minimal 4 GB VRAM activation footprint. Rollback/checkpoint APIs return `ZWAAN_STATUS_UNSUPPORTED` on stateless encoder contexts (fail-closed).
- **Timing Options:**
  - `[ ] Pre-v0.1.0` — high user utility (enables local RAG embeddings at launch), adds ~1–2 weeks + real-GGUF Colab check before RC.
  - `[ ] v0.2.0 additive minor` — *(lowest release risk)* ships text-gen `v0.1.0` cleanly now, then lands additive `/v1/embeddings` with zero ABI breakage.
  - `[ ] Deferred` — skip embeddings if Zwaan remains decode-only.

### 8.2 `D-ABI-2` — Multimodal Vision / Audio / OCR & `mmproj`

- **Proposed Design (separate sidecar header `include/zwaan_mm.h`; zero `libmtmd`/`libllama`/`libgomp`):**
  ```c
  typedef enum zwaan_media_kind { ZWAAN_MEDIA_IMAGE_RGB8 = 1, ZWAAN_MEDIA_AUDIO_PCM_F32 = 2 } zwaan_media_kind_t;

  typedef struct zwaan_mm_params {
      uint32_t struct_size;
      uint32_t abi_version;
      int32_t  n_gpu_layers;
      int32_t  n_threads;
      size_t   max_media_vram_bytes; /* fail-closed admission cap (e.g. 4 GB host) */
  } zwaan_mm_params_t;

  typedef struct zwaan_media_desc {
      uint32_t     struct_size;
      uint32_t     abi_version;
      uint32_t     kind;       /* zwaan_media_kind_t */
      uint32_t     n_channels; /* 3 RGB or 1 mono PCM */
      uint32_t     width;      /* or sample_count for audio */
      uint32_t     height;     /* 1 for audio */
      const void * data;
      size_t       data_bytes;
  } zwaan_media_desc_t;

  typedef struct zwaan_media_embd_handle zwaan_media_embd_t; /* opaque: holds soft-tokens + (t,h,w) M-RoPE spans or cross-KV */
  typedef struct zwaan_mm_context        zwaan_mm_context_t;

  typedef struct zwaan_mixed_batch {
      uint32_t                    struct_size;
      uint32_t                    abi_version;
      const zwaan_token_t *       tokens;
      const zwaan_pos_t *         positions;  /* or M-RoPE 3x stride when flags set */
      const zwaan_media_embd_t * const * media_spans;
      const size_t *              media_offsets;
      size_t                      n_tokens;
      size_t                      n_media;
  } zwaan_mixed_batch_t;

  ZWAAN_API zwaan_status_t zwaan_mm_load(zwaan_engine_t * eng, const char * mmproj_path, const zwaan_mm_params_t * mp, zwaan_mm_context_t ** out_mm);
  ZWAAN_API void           zwaan_mm_free(zwaan_mm_context_t * mm);
  ZWAAN_API zwaan_status_t zwaan_mm_encode_media(zwaan_mm_context_t * mm, const zwaan_media_desc_t * desc, zwaan_media_embd_t ** out_embd);
  ZWAAN_API void           zwaan_media_embd_free(zwaan_media_embd_t * embd);
  ZWAAN_API zwaan_status_t zwaan_eval_mixed_batch(zwaan_context_t * ctx, const zwaan_mixed_batch_t * batch);
  ```
  Pure-`libggml` ViT/SigLIP/Conformer encoders (`ggml_conv_2d`/`im2col_3d`, non-causal patch attn, spatial merge/pixel-shuffle). `qwen2vl`/`qwen3vl*` reuse existing 4-section `IMRoPE`; `mllama` adds persistent cross-KV; `gemma3n` adds AltUp/Laurel/MatFormer + multi-layer PLE; `chameleon` adds discrete VQ tokens.
- **Implementation Cost:** `12–18` files (new `libzwaan_mm` module or optional target), **`~2,500–4,500 LOC`**. Tests: synthetic patch-conv/projector tests, real `llava`/`qwen2vl`/`gemma3` `mmproj` smoke + golden logits, 4 GB VRAM OOM/fail-closed admission test, Rust `zwaan-core` + `zwaand` multipart/base64 image route tests. Prerequisites: real paired text+`mmproj` GGUFs + cooling-cleared GPU for ViT activation spikes. Risk: **High** (largest subsystem; per-VLM preprocessing/tiling bugs dominate).
- **Compatibility Implications:** Keeping `zwaan_mm.h` as a separate sidecar library/header preserves `include/zwaan_engine.h` (`47/47`) untouched with zero impact on text-only builds, wheel size, or C99 ABI users. Rust/Python bind it via an optional feature/module. **4 GB VRAM impact:** ViT patch activations can spike `300–1,500 MiB` — MUST be admitted explicitly in `estimate_native_memory()` and `ZwaanBufferPool` (`max_media_vram_bytes`). Prefix rollback invalidates media spans past `n_past` cleanly.
- **Timing Options:**
  - `[ ] Pre-v0.1.0` — blocks `v0.1.0` by weeks; not recommended unless launch explicitly requires VLM support.
  - `[ ] v0.2.0 additive minor` — start with `clip-mmproj` + `llava`/`gemma3` soft-token injection only, then `qwen2vl`/`qwen3vl` M-RoPE, then `mllama`/`chameleon`.
  - `[ ] Deferred` — keep all 16 `UNSUPPORTED` fail-closed until text-only `v0.1.0` stabilizes on SM86 + SM75.

### 8.3 `D-ABI-3` — Encoder-Decoder Split Graph (`t5`)

- **Proposed Design (additive optional symbols in `zwaan_engine.h` or `include/zwaan_encdec.h`):**
  ```c
  typedef struct zwaan_encdec_params {
      uint32_t struct_size;
      uint32_t abi_version;
      int32_t  max_src_tokens;
      uint32_t _pad;
  } zwaan_encdec_params_t;

  ZWAAN_API zwaan_status_t zwaan_encdec_encode(
      zwaan_context_t * ctx, zwaan_seq_id_t seq_id,
      const zwaan_token_t * src_tokens, size_t n_src,
      const zwaan_encdec_params_t * params);
  ZWAAN_API zwaan_status_t zwaan_encdec_clear_encoder_state(
      zwaan_context_t * ctx, zwaan_seq_id_t seq_id);
  ```
  Adds T5 relative position bucket bias op (`attn_rel_b.weight`), immutable per-`seq_id` cross-attention K/V slab separate from decoder self-KV, and decoder graph cross-attention layers reusing `zwaan_eval_decode()`.
- **Implementation Cost:** `7–10` files, **`~900–1,400 LOC`**. Tests: relative bucket parity test, synthetic enc-dec encode/decode/rollback/isolation tests, real `flan-t5-small` parity. Prerequisites: 1 real T5 GGUF (`<500 MiB`). Risk: **Medium** (rollback & prefix-sharing semantics split cleanly between self-KV and immutable cross-KV, but `t5` demand is narrow compared to causal LLMs).
- **Compatibility Implications:** 100% binary backward-compatible with v1 (`47/47` intact). Adds optional `zwaan_encdec_*` bindings in Rust/Python only if enabled. Moderate memory increase (`2 * n_layers * n_src * n_head_kv * hd` cross-KV per active seq), accounted in `estimate_native_memory()`. `zwaan_kv_rollback()` truncates decoder self-KV without dropping cross-KV; `zwaan_seq_reset()` clears both.
- **Timing Options:**
  - `[ ] Pre-v0.1.0` — low ROI vs delaying RC; only choose if seq2seq translation/summarization is a hard v0.1.0 requirement.
  - `[ ] v0.2.0 additive minor` — pairs well with `D-ABI-1` Phase 2 because both share T5 relative position bucket bias (`t5encoder`).
  - `[ ] Deferred` — keep `t5` `UNSUPPORTED` until an explicit seq2seq request lands.

### 8.4 `D-SUB-4` — Linear-Hybrid, Looped, Speculative/Draft, Diffusion & Ternary GPU

Sub-items have independent designs, costs, and ABI impacts (owner may choose per row):
- **(a) `kimi-linear` (`PARTIAL`), `kimi-k3`, `kimi-k31` (`UNSUPPORTED`):** *Internal only (no ABI change).* Requires asymmetric K/V widths in `NativeKvCache`/`PagedKvCache` (`kv_lora_rank + rope_dim` vs `kv_lora_rank`), 3D/4D `ssm_conv1d_{q,k,v}`, `ssm_a` `[1,n_head]`, sparse indexer for `k3`/`k31`. Cost: `6–9` files, `~800–1,500 LOC`. Needs real GGUFs (`k3` is 2.8T — impractical on 4 GB VRAM). Risk: Medium.
- **(b) `lfm3` (`UNSUPPORTED`):** *Internal only (no ABI change).* `llama_memory_hybrid_iswa` (ShortConv + mixed full/SWA attn + per-layer `rope_freqs` + `wqkv_gate` + sandwich norms; non-causal `decision` mode would share `D-ABI-1`). Cost: `5–7` files, `~500–800 LOC`. Needs real `lfm3` GGUF. Risk: Medium.
- **(c) `minimax-01`, `minimax-m1` (`UNSUPPORTED`):** *GGML substrate gap.* Lightning Attention requires `llm_graph_input_la` (`inp_slopes`, `inp_q_decay`, `inp_k_decay`, `inp_diag_decay`) + custom recurrent KV kernel absent from pinned `ggml-1579b02`. Cost: `~600–1,000 LOC` + GGML op upgrade (`minimax-01` is 456B MoE). Risk: High.
- **(d) `inkling2`, `inkling2_loop` (`UNSUPPORTED`):** *Internal only (no ABI change).* ShortConv + rel-pos bias + SiTU + QK clip; `inkling2_loop` expands virtual KV/conv slots (`n_slot = n_phys + (n_passes-1)*(core_end-core_start)`) + loop controllers. Cost: `6–8` files, `~700–1,100 LOC`. Needs real GGUFs. Risk: Medium.
- **(e) `gemma4-assistant` (`UNSUPPORTED`), `eagle3` (sidecar):** *Additive sidecar API (`include/zwaan_spec.h` or v2).* Needs hidden-state capture/injection hooks (`zwaan_context_get_hidden_view`, `zwaan_draft_eval_with_hidden`) to wire draft/MTP sidecars behind `zwaan_engine.h` without exposing internal buffers. Cost: `8–12` files, `~900–1,500 LOC`. Risk: Medium–High (rollback + KV truncation coordination between target & draft).
- **(f) `dream`, `llada`, `llada-moe`, `rnd1` (`UNSUPPORTED`):** *New non-causal runner API (incompatible with `zwaan_eval_decode`).* Masked diffusion runs iterative bidirectional remasking (`zwaan_diffusion_step(ctx, tokens, mask, step, &out_probs)`). Cost: `6–9` files, `~900–1,400 LOC`. Risk: Medium (separate serving scheduler contract; no KV cache).
- **(g) `bitnet` CUDA / `I2_S` / `#37` PPL (`PARTIAL`, CPU `VERIFIED_SYNTHETIC`):** *GGML substrate upgrade (no ABI change).* Pinned `ggml-cuda 1579b02` lacks `TQ1_0`/`TQ2_0` matmul kernels and `I2_S` enum (and `microsoft/bitnet-b1.58-2B-4T-gguf` ships `I2_S` only). Cost: `~400–800 LOC` custom CUDA kernel (or upstream GGML bump) + real `TQ1_0`/`TQ2_0` GGUF PPL gate (#37). Risk: Medium (ternary dequantization perf & numerical parity).
- **Compatibility Implications:** Sub-items (a), (b), (d), and (g) keep all 47 v1 symbols untouched and preserve existing rollback/VRAM accounting (except `inkling2_loop` multiplies slot KV budget by `n_passes`). Sub-items (c) and (g) require modifying or bumping pinned `ggml-1579b02` (impacts SBOM/provenance pinning). Sub-items (e) and (f) require additive optional sidecar headers so v1 callers remain 100% binary compatible.
- **Timing Options:**
  - `[ ] Pre-v0.1.0` — only feasible for narrow `bitnet` real-model check if a `TQ1_0`/`TQ2_0` GGUF is supplied; NOT recommended for (a)–(f).
  - `[ ] v0.2.0 additive minor` — prioritize (a) `kimi-linear` or (b) `lfm3` first when real GGUFs exist, then (e) `eagle3`/`gemma4-assistant` speculative sidecar if decode speed demands it, and (g) `bitnet` CUDA when evaluating a pinned GGML substrate bump.
  - `[ ] Deferred` — keep all fail-closed until real GGUFs, cooling-cleared GPU hardware, or explicit GGML-upgrade approval arrive.

> Note: Dense/MoE catalog entries (`gemma4-moe`, `qwen4exp`, and remaining dense/MoE `UNSUPPORTED` entries in `compatibility-registry.json`) are owned by `arch-dense` and excluded from this hybrid/subsystem packet.


