# Z10-Final `PARTIAL` & `UNSUPPORTED` Architecture Grouping (`61/61`)

> **Source of truth:** `docs/architecture/compatibility-registry.json` (`baseline_commit: 44bf69d672ff2f61a59ad7531be4d0e1068e4d77`, `159` total architectures: `34 VERIFIED_REAL_MODEL`, `64 VERIFIED_SYNTHETIC`, **`10 PARTIAL`**, **`51 UNSUPPORTED`**).
> **Enforced by:** `tests/test_compatibility_registry.py::test_unsupported_partial_grouping_matches_registry` (`61/61` exact set, status, and partition parity).
> **Canonical ABI packet:** `docs/architecture/z10f-subsystem-abi-escalations.md` (`include/zwaan_engine.h` frozen at `47/47` symbols, `ZWAAN_ENGINE_ABI_VERSION = 1u`).

---

## Summary Tally

- **`PARTIAL`:** `10`
- **`UNSUPPORTED`:** `51`
- **Total non-complete entries accounted for:** **`61 / 61`** (zero omissions, zero duplicates across all three partitions)

> **Cross-doc note:** Aligned with `docs/architecture/z10f-subsystem-abi-escalations.md` (since `17301f1`, `pangu-embedded` is removed from `D-ABI-1` — already `VERIFIED_SYNTHETIC` via `98d13c5` — and `eagle3` is explicitly labeled as a sidecar reference rather than a registry entry).

---

## Dimension 1 — Shared Missing Primitives (`10 + 51 = 61`)

| Group | Primitive / Blocker | `PARTIAL` | `UNSUPPORTED` | Total |
| --- | --- | ---: | ---: | ---: |
| `P1` | `bidi_encoder_pool` (encoders, embeddings, rerankers; +MoE/LoRA/`rel_pos_bias` variants) | 5 | 8 | 13 |
| `P2` | `multimodal_projector` / VQ / AltUp (`mmproj`, vision/audio/OCR, cross-KV VLM) | 0 | 16 | 16 |
| `P3` | `encoder_decoder` + `rel_pos_bias` (split enc/dec seq2seq) | 0 | 1 | 1 |
| `P4` | `mla_latent_kv` + sparse indexer / Hyper-Conn / KDA asymmetric KV | 1 | 10 | 11 |
| `P5` | `lightning_attn` (`llm_graph_input_la` absent in pinned `ggml-1579b02`) | 0 | 2 | 2 |
| `P6` | `looped_block` / `hybrid_iswa` / `ShortConv`+`rel_pos_bias` | 0 | 3 | 3 |
| `P7` | `diffusion_lm` (non-autoregressive masked diffusion loop) | 0 | 4 | 4 |
| `P8` | `mtp_draft_sidecar` (speculative draft execution sidecar) | 0 | 1 | 1 |
| `P9` | `ternary_cuda` / `I2_S` (CUDA `TQ1_0`/`TQ2_0` kernels & `I2_S` absent in `1579b02`) | 1 | 0 | 1 |
| `P10` | `lora_switch` (specialized LoRA-adapter switch layers) | 0 | 1 | 1 |
| `P11` | Existing runner / HW-blocked / GPU bug / legacy or stub spec | 3 | 5 | 8 |
| **Sum** | | **10** | **51** | **61** |

---

## Dimension 2 — C ABI Requirements (`10 + 51 = 61`)

| Bucket | Requirement | `PARTIAL` | `UNSUPPORTED` | Total |
| --- | --- | ---: | ---: | ---: |
| `D-ABI-1` | Additive embedding/pooling/`token_type_ids`/KV-less encoder ABI | 5 | 8 | 13 |
| `D-ABI-2` | Sidecar `include/zwaan_mm.h` media/projector/M-RoPE/cross-KV ABI | 0 | 16 | 16 |
| `D-ABI-3` | Split encoder-decoder `zwaan_encdec_encode()` + cross-KV rollback ABI | 0 | 1 | 1 |
| `D-SUB-4` | Looped, MTP sidecar, diffusion, linear-hybrid, ISWA & ternary GPU escalation | 2 | 12 | 14 |
| `ZERO-ABI` | Zero C ABI v1 change (internal graph, sparse indexer, LoRA-switch, HW-blocked, or stub) | 3 | 14 | 17 |
| **Sum** | | **10** | **51** | **61** |

---

## Dimension 3 — Subsystem Dependencies (`10 + 51 = 61`)

| Subsystem | Required Runtime / Substrate Work | `PARTIAL` | `UNSUPPORTED` | Total |
| --- | --- | ---: | ---: | ---: |
| `EncoderRunner` | KV-less bidirectional runner + Host pooling/L2 norm + `token_type_ids` | 5 | 8 | 13 |
| `MM-Sidecar` | `zwaan_mm.h` ViT/SigLIP/Conformer encoders + `estimate_native_memory()` 4 GB admission | 0 | 16 | 16 |
| `EncDecRunner` | Dual encoder/decoder graph + immutable cross-KV + `attn_rel_b` buckets | 0 | 1 | 1 |
| `Latent-PagedKV` | Asymmetric/latent `PagedKvCache` + sparse indexer + Hyper-Conn / PLE integration | 1 | 11 | 12 |
| `Hybrid-ISWA-Loop` | `llama_memory_hybrid_iswa`, virtual-slot looped KV, or `ShortConv`+`rel_pos_bias` | 0 | 3 | 3 |
| `DiffusionRunner` | Non-causal iterative masked remasking decode loop | 0 | 4 | 4 |
| `MtpSidecar` | Hidden-state speculative/MTP draft execution contract | 0 | 1 | 1 |
| `GGML-Upgrade` | Pinned `ggml-1579b02` kernel/input upgrade (CUDA `TQ1_0`/`TQ2_0`/`I2_S` or Lightning Attn) | 1 | 2 | 3 |
| `LoRA-Switch` | Adapter-routing switch layers in `NativeWeightModel` | 0 | 1 | 1 |
| `Qwen2Runner-HW` | Existing `Qwen2Runner` + physical HW (`>=48 GiB` RAM / SM86 / SM75), graph fix, or upstream spec | 3 | 4 | 7 |
| **Sum** | | **10** | **51** | **61** |

---

## Canonical 61-Architecture Mapping (`10 PARTIAL` + `51 UNSUPPORTED`)

| ID | Status | Dim 1 | Dim 2 | Dim 3 | Key Blocker / Note |
| --- | --- | --- | --- | --- | --- |
| `bert` | `PARTIAL` | `P1` | `D-ABI-1` | `EncoderRunner` | Primitives verified; C ABI v1 lacks embeddings/pooling/`token_type_ids` |
| `bitnet` | `PARTIAL` | `P9` | `D-SUB-4` | `GGML-Upgrade` | CPU `TQ1_0`/`TQ2_0` E2E; CUDA kernels & HF `I2_S` absent in `1579b02`; `#37` PPL gate |
| `gemma4-moe` | `PARTIAL` | `P11` | `ZERO-ABI` | `Qwen2Runner-HW` | CPU real OK; SM86 `cos=0.988668`; SM75 real untested; 95°C thermal abort |
| `gritlm` | `PARTIAL` | `P1` | `D-ABI-1` | `EncoderRunner` | Primitives verified; C ABI v1 lacks unified embedding/pooling output |
| `jina-bert-v2` | `PARTIAL` | `P1` | `D-ABI-1` | `EncoderRunner` | ALiBi encoder primitives verified; C ABI v1 embedding gap |
| `kimi-linear` | `PARTIAL` | `P4` | `D-SUB-4` | `Latent-PagedKV` | KDA + asymmetric NoPE MLA KV widths; `ssm_conv1d_{q,k,v}` & `ssm_a` |
| `modern-bert` | `PARTIAL` | `P1` | `D-ABI-1` | `EncoderRunner` | SWA+RoPE encoder primitives verified; C ABI v1 embedding gap |
| `nomic-bert` | `PARTIAL` | `P1` | `D-ABI-1` | `EncoderRunner` | Primitives verified; C ABI v1 embedding gap |
| `plamo2` | `PARTIAL` | `P11` | `ZERO-ABI` | `Qwen2Runner-HW` | Wave B: SM75 GPU fail-closed non-finite logits; CPU emits `[0]*16` (`90b44c0fdcab6576`); `RopeMode::Neox` fix (`44bf69d`) pending real-checkpoint check |
| `qwen4exp` | `PARTIAL` | `P11` | `ZERO-ABI` | `Qwen2Runner-HW` | 3-shard `pp=64` verified; `pp>2048` HW-blocked (`>=48 GiB` RAM); MTP sidecar unsupported |
| `bailingmoe3` | `UNSUPPORTED` | `P4` | `ZERO-ABI` | `Latent-PagedKV` | MLA + DeltaNet + MoE latent KV & routing integration |
| `chameleon` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | VQ-VAE discrete image tokenization + multimodal I/O |
| `clip-mmproj` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | Header parsed on disk; CLIP/SigLIP projector execution fail-closed |
| `cogvlm` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | Visual expert dual projections + `mmproj` |
| `deepseek2-ocr` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | Vision OCR `mmproj` + MLA + MoE |
| `deepseek32` | `UNSUPPORTED` | `P4` | `ZERO-ABI` | `Latent-PagedKV` | Sparse indexer over MLA + grouped MoE + Hyper-Conn |
| `deepseek4` | `UNSUPPORTED` | `P4` | `ZERO-ABI` | `Latent-PagedKV` | MLA + SWA + sinks + Hyper-Conn + MoE (`1476L` upstream) |
| `deepseek41` | `UNSUPPORTED` | `P4` | `ZERO-ABI` | `Latent-PagedKV` | Adds PLE + MLA + sinks + Hyper-Conn + MoE |
| `dream` | `UNSUPPORTED` | `P7` | `D-SUB-4` | `DiffusionRunner` | Non-autoregressive masked diffusion decoding loop |
| `eurobert` | `UNSUPPORTED` | `P1` | `D-ABI-1` | `EncoderRunner` | Bidirectional RMSNorm/SwiGLU encoder + pooling |
| `gemma-embedding` | `UNSUPPORTED` | `P1` | `D-ABI-1` | `EncoderRunner` | Bidirectional Gemma3 encoder + pooling |
| `gemma-embedding2` | `UNSUPPORTED` | `P1` | `D-ABI-1` | `EncoderRunner` | Bidirectional Gemma4-style encoder + pooling |
| `gemma3n` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | AltUp/Laurel/MatFormer + multi-layer PLE + multimodal sidecar |
| `gemma4-assistant` | `UNSUPPORTED` | `P8` | `D-SUB-4` | `MtpSidecar` | Header parsed on disk (`49` tensors); MTP draft sidecar contract |
| `glm-dsa` | `UNSUPPORTED` | `P4` | `ZERO-ABI` | `Latent-PagedKV` | MLA + sparse indexer + sigmoid grouped MoE + Hyper-Conn |
| `glm5-next` | `UNSUPPORTED` | `P4` | `ZERO-ABI` | `Latent-PagedKV` | MLA + DeltaNet + Hyper-Conn + sparse indexer + MoE |
| `gptj` | `UNSUPPORTED` | `P11` | `ZERO-ABI` | `Qwen2Runner-HW` | Legacy arch; no dedicated `gptj.cpp` in `1579b02` |
| `graniteswitch` | `UNSUPPORTED` | `P10` | `ZERO-ABI` | `LoRA-Switch` | Specialized LoRA-adapter switch layers (`granite-switch.cpp`) |
| `hunyuan_vl` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | Vision projector sidecar + multimodal API |
| `hy_v4` | `UNSUPPORTED` | `P11` | `ZERO-ABI` | `Latent-PagedKV` | `mla_latent_kv` + MoE; unprioritized in Z10-Final |
| `hy_v4_flash` | `UNSUPPORTED` | `P11` | `ZERO-ABI` | `Qwen2Runner-HW` | Unverified lineage (distinct from Qwen Flash Next) |
| `inkling2` | `UNSUPPORTED` | `P6` | `D-SUB-4` | `Hybrid-ISWA-Loop` | ShortConv + `rel_pos_bias` (no RoPE) + SiTU + QK clip + MoE |
| `inkling2_loop` | `UNSUPPORTED` | `P6` | `D-SUB-4` | `Hybrid-ISWA-Loop` | Virtual-slot looped KV expansion + loop controllers |
| `internvl` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | InternViT `mmproj` + dynamic tiling + multimodal API |
| `jina-bert-v3` | `UNSUPPORTED` | `P1` | `D-ABI-1` | `EncoderRunner` | Bidirectional encoder + task LoRA adapters |
| `kimi-k3` | `UNSUPPORTED` | `P4` | `D-SUB-4` | `Latent-PagedKV` | 2.8T MLA + KDA + sparse indexer + Hyper-Conn |
| `kimi-k31` | `UNSUPPORTED` | `P4` | `D-SUB-4` | `Latent-PagedKV` | MLA + KDA + SSM + sparse indexer + Hyper-Conn |
| `lfm3` | `UNSUPPORTED` | `P6` | `D-SUB-4` | `Hybrid-ISWA-Loop` | `llama_memory_hybrid_iswa` + `rope_freqs` + `wqkv_gate` + `decision` mode |
| `llada` | `UNSUPPORTED` | `P7` | `D-SUB-4` | `DiffusionRunner` | Non-autoregressive masked diffusion outside causal decode |
| `llada-moe` | `UNSUPPORTED` | `P7` | `D-SUB-4` | `DiffusionRunner` | Masked diffusion MoE |
| `llama-embed` | `UNSUPPORTED` | `P1` | `D-ABI-1` | `EncoderRunner` | Pooling output API gap in C ABI v1 |
| `llava` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | `llama` text backbone; CLIP `mmproj` & image embedding API blocked |
| `minicpmv` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | SigLIP/resampler `mmproj` + audio/vision API |
| `minimax-01` | `UNSUPPORTED` | `P5` | `D-SUB-4` | `GGML-Upgrade` | Lightning Attention (`llm_graph_input_la`) absent in `ggml-1579b02` |
| `minimax-m1` | `UNSUPPORTED` | `P5` | `D-SUB-4` | `GGML-Upgrade` | Not in `1579b02`; Lightning + softmax hybrid MoE |
| `minimax-m3` | `UNSUPPORTED` | `P4` | `ZERO-ABI` | `Latent-PagedKV` | SwiGLU-OAI + ALiBi/sparse indexer + Hyper-Conn + 428B MoE |
| `mistral-large4` | `UNSUPPORTED` | `P4` | `ZERO-ABI` | `Latent-PagedKV` | MLA + sparse indexer + softcap + temp scale + MoE |
| `mistral4` | `UNSUPPORTED` | `P11` | `ZERO-ABI` | `Qwen2Runner-HW` | 6-line stub in `1579b02`; awaiting stable upstream spec |
| `mllama` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | Not in `1579b02`; vision encoder + persistent cross-attn KV |
| `mobilellm` | `UNSUPPORTED` | `P11` | `ZERO-ABI` | `Qwen2Runner-HW` | Maps to `llama` runner; layer weight-sharing & HF mapping unverified |
| `moondream` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | Not in `1579b02`; Phi + SigLIP VLM sidecar |
| `neo-bert` | `UNSUPPORTED` | `P1` | `D-ABI-1` | `EncoderRunner` | Bidirectional RMSNorm/SwiGLU encoder |
| `nomic-bert-moe` | `UNSUPPORTED` | `P1` | `D-ABI-1` | `EncoderRunner` | Bidirectional MoE encoder + pooling |
| `paddleocr` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | Vision OCR `mmproj` sidecar |
| `pixtral` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | `mistral3` text backbone; Pixtral ViT `mmproj` & image API blocked |
| `qwen2vl` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | ViT `mmproj` + 3D M-RoPE + multimodal embedding API |
| `qwen3vl` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | DeepStack ViT `mmproj` + 3D M-RoPE |
| `qwen3vlmoe` | `UNSUPPORTED` | `P2` | `D-ABI-2` | `MM-Sidecar` | ViT/audio `mmproj` + DeepStack + MoE |
| `rnd1` | `UNSUPPORTED` | `P7` | `D-SUB-4` | `DiffusionRunner` | Masked diffusion MoE |
| `t5` | `UNSUPPORTED` | `P3` | `D-ABI-3` | `EncDecRunner` | Dual encoder + cross-KV decoder + `attn_rel_b` buckets |
| `t5encoder` | `UNSUPPORTED` | `P1` | `D-ABI-1` | `EncoderRunner` | Bidirectional encoder + relative position bias + pooling |
