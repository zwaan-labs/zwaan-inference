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
  - **CPU backend (`ggml-cpu`)**: `GGML_TYPE_TQ1_0` (enum `34`, block `256`, `54 B`) and `GGML_TYPE_TQ2_0` (enum `35`, block `256`, `66 B`) **are implemented** (`ggml-cpu.c:410,416` with `vec_dot_tq1_0_q8_K` / `vec_dot_tq2_0_q8_K`, and `ops.cpp` `get_rows`/`mul_mat`). Verified in `engine/src/zwaan_quant_caps.cpp:69-70` and executed end-to-end in `tests/cpp/test_zwaan_arch_encoder_embed.cpp`.
  - **CUDA backend (`ggml-cuda`)**: Zero `TQ1_0` / `TQ2_0` matmul kernels exist in `ggml/src/ggml-cuda/` (verified by source scan). Running `TQ1_0`/`TQ2_0` weights on CUDA **must fail-closed** (or run on CPU via `ggml_supports_ternary_type(type, on_gpu=true) == false`).
  - **`I2_S` format**: Microsoft `bitnet.cpp`'s custom `I2_S` quantization enum is **not** present in pinned upstream `ggml-1579b02`. Only `TQ1_0`/`TQ2_0` (and standard GGML types) exist.
  - **Activation nuance**: Upstream `llama.cpp-v240` `src/models/bitnet.cpp:116` uses `LLM_FFN_SILU` + `attn_sub_norm` + `ffn_sub_norm`, while HuggingFace `BitNet-b1.58-2B-4T` uses `ReLU²` (`sqr(relu(gate)) * up`). `bitnet::build_bitnet_model_graph()` supports both via `BitNetConfig::use_relu_sqr` (default `false` matching `1579b02`).
- **Status**: **`PARTIAL`** — CPU graph + `TQ1_0`/`TQ2_0` execution verified synthetically (`tests/cpp/test_zwaan_arch_encoder_embed.cpp`); GPU ternary kernels and `NativeWeightModel`/`Qwen2Runner` dispatch remain missing.

---

## 5. Non-ABI-Breaking Internal Runtime Integration Contract (SSM / Hybrid / RWKV / BitNet)

The following architectures have **real, validated, tested GGML compute graphs integrated with `RecurrentStateStore`** on `sprint/z10f-arch-hybrid`, yet remain **fail-closed in `extract_and_validate_arch()` / `zwaan_model_load()`** until the non-owned runtime dispatch files are wired during integration:

| Files requiring narrow wiring (outside `arch-hybrid` exclusive ownership) | Required change |
|---|---|
| `engine/src/zwaan_arch_desc.cpp` | Switch `map_arch_profile` / `extract_and_validate_arch` to call `validate_ssm_rwkv_bitnet_encoder_arch()` once loader+runner hooks below land. |
| `engine/src/zwaan_weight_loader.cpp` | Bind `ssm_x`, `ssm_dt` (proj), `ssm_d`, `ssm_conv1d.bias`, `ssm_{dt,b,c}_norm`, `shortconv.*`, `kda_*`, `time_mix_*`, `channel_mix_*`, `attn_sub_norm`, `ffn_sub_norm`, `token_embd_norm`. |
| `engine/src/zwaan_qwen2_create.cpp` | Call `ssm::build_recurrent_store_config()` for SSM/hybrid/RWKV architectures (allocating zero KV for pure SSM/RWKV and allocating KV only on attention layers for Jamba/Nemotron-H/GraniteHybrid/LFM2/Kimi-Linear; double-buffering `parallel` KV+SSM for Falcon-H1). |
| `engine/src/zwaan_qwen2_graph.cpp` | Dispatch to `ssm::build_hybrid_model_graph()`, `rwkv::build_rwkv_model_graph()`, or `bitnet::build_bitnet_model_graph()` (note `zwaan_qwen2_graph.cpp` is 914L — add a thin call site only to stay `<1000L`). |
| `engine/src/zwaan_memory_estimate.cpp` | Account for `ssm_x`, `ssm_d`, `time_mix_*`, `shortconv.*`, `kda_*`, and ShortConv-only `ssm_bytes_seq == 0` slots (reuse `ssm::estimate_recurrent_memory_bytes()`). |

---

## 6. Looped-Block & Next-Gen Experimental Families (`inkling2-loop`, issue #55)

- **Hyper-Connections (`build_hc_mix` / `build_hc_combine`)**: Already implemented as reusable primitives in `engine/src/zwaan_hybrid_ops.cpp` and exercised on `qwen4exp`.
- **Looped Transformer Blocks (`inkling2-loop`)**: Verified from pinned reference `llama.cpp-v240/src/models/inkling2-loop.cpp`: physical weights are shared across `n_passes` over `[core_start, core_end)`, while each logical pass expands to a **distinct KV and conv cache slot** (`n_slot = n_phys + (n_passes - 1) * (core_end - core_start)`), plus low-rank `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` and `msg_query` gating tensors and `attn_res_block_size` residual banks.
- **Status**: **`UNSUPPORTED`** — requires virtual-slot KV/recurrent mapping (`logical_slot -> physical_weight_layer`) and loop-controller tensors in `NativeWeightModel`/`Qwen2Runner` before honest registration. No stub added.

---

## 7. Pinned GGML Substrate Guard & Additional Inventory Families

- **Pinned `ggml_rwkv_wkv7` AVX-512 alignment constraint (`ops.cpp:12054,12068`)**: Under AVX-512 (`GGML_F32_STEP = 64`), `ggml_compute_forward_rwkv_wkv7_f32` lacks a tail guard for `wkv_head_size % 64 != 0` and overflows the state tensor buffer if `head_size < 64` (empirically hit with `head_size = 16` in `test_zwaan_arch_hybrid_ssm`). `rwkv::extract_rwkv_config()` and `rwkv::build_rwkv7_time_mix()` now fail-closed unless `(wkv_head_size % 64) == 0`.
- **Additional inventory candidates (`arch-inventory` #36) deferred (`UNSUPPORTED`, zero stubs)**:
  - Hybrid/recurrent variants: `plamo2` (hybrid Mamba2+attention w/ distinct norm layout), `arwkv7` (attention-hybrid RWKV-7), `minimax-01` (lightning attention + MoE).
  - Hybrid config-only note: `rwkv6qwen2` has config/code-path scaffolding in `zwaan_rwkv_ops.cpp` (`is_qrwkv = (lw.tm_first == nullptr)`) using `ggml_gated_linear_attn`, not yet exercised by a synthetic test (`PARTIAL`).
  - Additional encoder variants beyond the 5 synthetically tested: `nomic-bert-moe`, `jina-bert-v3`, `neo-bert`, `eurobert`, `gemma-embedding`, `gemma-embedding2`, `llama-embed` (share the same §1 C ABI v1 embedding/pooling gap).

