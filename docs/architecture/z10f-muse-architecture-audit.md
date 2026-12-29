# Meta Muse Architecture Audit — `muse-glimmer` & `muse-spark` (S0-C)

- **Worktree / Base:** `sprint/z10f-arch-reg` synced to `547cedca2d303735fd8f85c3656b7bc4ca78b09f` (`docs/plans/z10f-final-audit.md` immutable).
- **Method:** Read-only inspection of pinned unmodified `llama.cpp` `1579b02` (`scratch/llama.cpp-v240/src/models/muse-{glimmer,spark}.cpp`, `conversion/muse_{glimmer,spark}.py`, `src/llama-{arch,model,hparams}.cpp`), live HF API + HTTP `Range` GGUF v3 headers (zero multi-GB downloads), and Zwaan engine files. Neither `muse-glimmer` nor `muse-spark` currently appears anywhere in `engine/`.
- **Evidence tags:** `[VERIFIED-HEADER]` = HTTP Range GGUF v3 header; `[VERIFIED-API]` = HF REST API JSON; `[VERIFIED-CODE]` = read directly in repo or `llama.cpp-v240`.

---

## 1. `muse-glimmer` (Meta Muse Glimmer 1.5 — 30B Dense + ViT-G/14 + DFlash2)

### 1.1 Exact Upstream Spec & Real GGUF Metadata `[VERIFIED-CODE]`, `[VERIFIED-HEADER]`

- **Source refs:** `src/models/muse-glimmer.cpp:1-188`, `conversion/muse_glimmer.py:1-183`, `src/llama-arch.cpp:84,575,595`, **`src/llama-model.cpp:3817-3869`**.
- **CRITICAL RoPE correction:** `llama-model.cpp:3837` returns **`LLAMA_ROPE_TYPE_NORM`** (`RopeMode::Normal = 0`), **NOT** `LLAMA_ROPE_TYPE_NEOX`! `conversion/muse_glimmer.py:14-23,59-63` explicitly unpermutes HF Q/K from `rotate_half` into interleaved `NORM` layout.
- **Verified public non-gated GGUF headers:**
  - `ggml-org/Muse-Glimmer-1.5-30B-GGUF @ 4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa` (`Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `19,246,235,712 B` / `17.92 GiB`, `731` tensors, `F32:313 Q8_0:262 Q4_K:156`, `tokenizer.ggml.pre="llama4"`).
  - `unsloth/Muse-Glimmer-1.5-30B-GGUF @ 3fd47b689ebdc2e160b537717cae869a85e1811a` (`Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf`, `10,740,580,128 B` / `10.00 GiB`, `731` tensors, `F32:313 IQ3_XXS:160 IQ2_S:88 Q4_K:80 IQ3_S:73 IQ2_XXS:16 Q3_K:1`, **`tokenizer.ggml.pre="inkling2"`** — pretokenizer tag mismatch vs `ggml-org`'s `"llama4"`!).

| Key / Field | Verified Value (`Muse-Glimmer-1.5-30B`) | Conversion / Graph Semantics |
|---|---|---|
| `general.architecture` | `"muse-glimmer"` | `LLM_TYPE_30B` when `n_layer == 52` (`muse-glimmer.cpp:17`) |
| `block_count` / `embedding_length` / `feed_forward_length` | `52` / `6656` / `19968` | Dense SwiGLU (`ffn_gate/up/down`) |
| `attention.head_count` / `head_count_kv` / `key_length` / `value_length` | `32` / `2` / `128` / `128` | GQA 16:1 |
| `attention.layer_norm_rms_epsilon` | `1e-5` (`9.9999997e-06`) | All pre-norms & final `output_norm` |
| `post_norm_eps` (hardcoded upstream) | **`1e-8f`** (`muse-glimmer.cpp:64`) | Distinct from `f_norm_rms_eps`! Used for `attn_post_norm` & `ffn_post_norm` |
| `attention.sliding_window` / `sliding_window_pattern` | `2048` / `[T, T, T, F] × 13` | `LLAMA_SWA_TYPE_STANDARD`; `rope_pattern = is_swa_impl` (`:13-14`, global layers = **NoPE**, SWA layers = RoPE!) |
| `rope.freq_base` / `rope.freq_base_swa` (opt) | `500000.0` / defaults to `rope.freq_base` | `LLAMA_ROPE_TYPE_NORM` (`RopeMode::Normal`) |
| `logit_scale` / `final_logit_softcapping` | `0.19611613` (`output_multiplier`) / `20.0` | `output @ cur * logit_scale`, then `cap * tanh(x / cap)` (`:172-180`) |
| `context_length` | `1,048,576` | Nominal max trained context |
| `tokenizer.ggml.model` / `pre` / special IDs | `gpt2` / `llama4` (`ggml-org`) or `inkling2` (`unsloth`) | `bos=200000`, `eos=200001`, `eot=200008`, `pad=200018` (`202,048` vocab) |
| Conversion folds (`conversion/muse_glimmer.py`) | `weight + 1.0` on `*layernorm.weight` (`:31-33`); `q_norm = full(hd, qk_scale_factor)`, `k_norm = ones(hd)` (`:67-77`) | Standard `ggml_rms_norm * w` works directly with zero special runtime scaling |

**Tensor list (verified 731 tensors in both GGUFs):** `token_embd.weight`, `output_norm.weight`, `output.weight`, and per `blk.0..51`: `attn_norm.weight`, `post_attention_norm.weight`, `attn_{q,k,v,output}.weight`, `attn_{q,k}_norm.weight`, `attn_gate.weight` `{n_embd, n_embd_head_k * n_head}`, `ffn_norm.weight`, `post_ffw_norm.weight`, `ffn_{gate,up,down}.weight`.

### 1.2 Op Check vs Unmodified GGML `1579b02` & Zwaan (`zwaan_qwen2_graph.cpp`) `[VERIFIED-CODE]`

| Primitive (`muse-glimmer.cpp`) | GGML `1579b02` | Zwaan Current State | Delta Needed |
|---|---|---|---|
| Weightless embedding RMSNorm (`:70`: `build_norm(inpL, nullptr, nullptr, RMS, -1)`) | Yes (`ggml_rms_norm`) | `zwaan_qwen2_graph.cpp:408` requires non-null `model_->tok_norm()` | **Tiny flag:** `tok_norm_no_weight` (1 `if` branch) |
| `post_norm_eps = 1e-8f` (`:64,128,153`) | Yes (`ggml_rms_norm`) | `zwaan_qwen2_graph.cpp:682,786` pass `arch.norm_eps` | **Tiny field:** `float post_norm_eps = 0.0f` (fallback to `norm_eps`) |
| `attn_gate` dim-wise `sigmoid(W @ attn_inp) * attn_out` before `wo` (`:97,119-125`) | Yes | **Already exists!** `attn_gate_kind = 2` (`zwaan_arch_ops.cpp:272-282`, same as `afmoe`) | **0 code** (just set flag) |
| `[T,T,T,F]` SWA + NoPE on global layers (`:13-14`, `llama-hparams.cpp:356`) | Yes | **Already exists!** `is_swa_layer` + `use_rope_at(il)` (`zwaan_arch_ops.cpp:122`, `granite_swa` `:561`) | **0 code** (populate `use_rope_layer = is_swa_layer`) |
| `RopeMode::Normal` + QK-norm + SwiGLU + `logit_scale` + `final_logit_softcap` | Yes | **Already exists!** (`zwaan_arch_desc.h:209`, `zwaan_qwen2_graph.cpp:851-857`) | **0 code** (set fields) |
| Sandwich norms (`attn_post_norm`, `ffn_post_norm`) | Yes | **Already exists!** (`ResidualStyle::SandwichNorm`) | **0 code** (pair with `post_norm_eps`) |

**Text backbone verdict:** **ZERO-ABI / 0-GGML-patch**, ~`20–30` LOC (`ArchKind::MuseGlimmer` catalog entry + `tok_norm_no_weight` + `post_norm_eps` + `rope_pattern` reuse + pretokenizer alias check for `llama4`/`inkling2`). **Do NOT forget `pretokenizer` audit** (`llama4` vs `inkling2` discrepancy between `ggml-org` and `unsloth` GGUFs).

### 1.3 `muse-glimmer` T4 (15 GiB VRAM / 51 GiB RAM) Fit & Companion Artifacts `[VERIFIED-API]`, `[VERIFIED-HEADER]`

| File | Repo @ SHA | Size (B / GiB) | Verdict on T4 High-RAM + Zwaan |
|---|---|---|---|
| `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` | `unsloth @ 3fd47b689ebd...` | `10,740,580,128` / `10.00 GiB` | Fits T4 VRAM; uses `IQ2_XXS/IQ2_S` (`IQ2_XXS` is `ImplementedUnverified`) |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf` | `unsloth @ 3fd47b689ebd...` | `13,124,419,872` / `12.22 GiB` | **Best T4 VRAM candidate** (verify exact dtype histogram before S1) |
| `Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf` | `unsloth @ 3fd47b689ebd...` | `14,115,152,160` / `13.15 GiB` | Tight in 15 GiB VRAM; comfortable with partial offload / 51 GiB RAM |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | `unsloth @ 3fd47b689ebd...` | `15,686,273,120` / `14.61 GiB` | Exceeds 15 GiB VRAM with KV; **fits 51 GiB RAM** split CPU+GPU |
| `Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | `ggml-org @ 4d7120d7c927...` | `19,246,235,712` / `17.92 GiB` | All `Q4_K/Q8_0/F32` (`Verified`); requires CPU+GPU split in 51 GiB RAM |
| `Muse-Glimmer-1.5-30B-NVFP4.gguf` | `unsloth @ 3fd47b689ebd...` | `16,358,746,144` / `15.24 GiB` | **`Unsupported`** (`ggml_needs_scale=true` in `zwaan_quant_caps.cpp:75`) |
| `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` | `ggml-org @ 4d7120d7c927...` | `1,573,620,736` / `1.47 GiB` | Shared-`fc` DFlash2 (`81` tensors, `block_size=16`, `causal=false`, `mask_id=201818`); needs `enc.output_norm.weight` + non-causal + `mask_id` fixes |
| `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | `ggml-org @ 4d7120d7c927...` | `2,055,298,080` / `1.91 GiB` | **D-ABI-2 multimodal delta** (`projector_type="muse-glimmer-1.5"`, `50` ViT-G/14 blocks, `n_embd=1536`, `n_ff=8960`, `head_count=16`, `patch=14`, `merge=2`, `image_size=896`, dual `v.patch_embd.weight{.1}`, 3-layer MLP `mm.{0,1,2}.weight`, `810` tensors; temporal `pt=2` slab summed into conv2d at conversion, `conversion/muse_glimmer.py:123-127`) |

---

## 2. `muse-spark` (Meta Muse Spark Open — 816B-A42B Latent MoE + Vision + Audio)

### 2.1 Upstream Spec & Verified Shard-1 Header `[VERIFIED-CODE]`, `[VERIFIED-HEADER]`

- **Source refs:** `src/models/muse-spark.cpp:1-225`, `conversion/muse_spark.py:1-222`, `src/llama-arch.cpp:85,579-580,606-607,653-657`, `src/llama-model.cpp:3839` (`LLAMA_ROPE_TYPE_NORM`).
- **Verified header:** `ggml-org/Muse-Spark-Open-816B-A42B-GGUF @ ada96652107984f184027153a77ec250d67ed271` shard 1 (`13,075,766 B`, `split.count=22`, `split.tensors.count=1429`, `general.architecture="muse-spark"`, `general.size_label="256x24B"`):
  - `block_count=62`, `embedding_length=8192`, `feed_forward_length=16384`, `head_count=128`, `head_count_kv=16`, `key_length=value_length=64`, `context_length=1,048,576`.
  - `expert_count=256`, `expert_used_count=8`, `expert_feed_forward_length=4096`, `moe_latent_size=4096`, `expert_gating_func=2` (`SIGMOID`), `expert_weights_norm=true`, `expert_weights_scale=1.0`.
  - `rms_eps=1e-5`, `post_norm_epsilon=1e-8`, `sliding_window=2048`, `rope.freq_base=rope.freq_base_swa=500000.0`, `logit_scale=0.17677669`, `final_logit_softcapping=20.0`.
  - `sliding_window_pattern = [T, F, T, T, T, F, ..., T, T, T, F]` (`46` SWA / `16` global layers; `rope_pattern = is_swa_impl`).
  - `tokenizer.ggml.model="gpt2"`, `pre="gpt-4o"`, `bos=200000`, `eos=200001`, `eot=200008`, `pad=200018`.

### 2.2 Primitive Delta vs GGML `1579b02` & Zwaan `[VERIFIED-CODE]`

All individual math ops (`ggml_rms_norm`, `ggml_mul`, `ggml_add`, `ggml_sigmoid`, `ggml_mul_mat`, `ggml_mul_mat_id`, `ggml_tanh`, `ggml_rope_ext`) exist in unmodified GGML `1579b02`. However, `muse-spark` requires **6 distinct graph/loader primitives** not present in Zwaan's dense/MoE builder:

1. **Weightless embedding RMSNorm** (`muse-spark.cpp:88`) — shared with `muse-glimmer`.
2. **Weightless per-head `attn_o_norm` before `sigmoid(attn_gate)`** (`:130-137`): reshape `attn_out` to `[head_dim, n_head, n_tokens]` -> weightless `ggml_rms_norm(rms_eps)` -> reshape back -> multiply by `sigmoid(attn_gate @ attn_norm)`.
3. **Weightless `attn_post_norm` (`post_norm_epsilon`)** (`:145`) — no tensor weight.
4. **Norm-preserving learned residual gates** (`:54-60,153-155,195-197`): `blk.{i}.{attn,ffn}_resid_{alpha,beta}.weight {n_embd}` (pre-resolved in `conversion/muse_spark.py:127-140` with `alpha^2 + beta^2 = 1`), replacing `inp + branch` with `inp * alpha + branch * beta`.
5. **Latent-space MoE** (`:62-75,162-193`): router reads **full stream** (`ffn_gate_inp {n_embd, n_expert}`, `ffn_exp_probs_b`), experts operate in narrower **`moe_latent_size=4096`** via `ffn_latent_down {n_embd, n_embd_moe}` -> `ffn_pre_exp_norm` -> experts (`ffn_post_exp_norm` inside MoE with `post_norm_eps`) -> `ffn_latent_up {n_embd_moe, n_embd}`.
6. **Reversed `ffn_post_norm`** (`:191-192`): **scale by `ffn_post_norm` THEN apply `ggml_rms_norm(post_norm_eps)`** (opposite order to standard `rms_norm(x) * w`!).
7. **Multimodal towers (`D-ABI-2`):** Reuses `muse-glimmer-1.5` vision encoder + adds **`muse-spark-audio`** (`conversion/muse_spark.py:149-222`: raw waveform `num_mel_bins=1`, staged 1D conv blocks `A_ENC_PATCH_{PROJ,NORM}`, `A_ENC_CONV1D{,_NORM}`, `A_ENC_FFN_{UP,DOWN}`, `A_{PRE,POST}_NORM`, `A_MMPROJ_FC`).

### 2.3 Scale & Verdict — **`HARDWARE_BLOCKED`** `[VERIFIED-API]`

| Repo @ SHA (`gated=false`) | Quant | Shards | Total Size (Bytes) | GiB / GB |
|---|---|---:|---:|---:|
| `unsloth/Muse-Spark-Open-816B-A42B-GGUF @ c00670568b6ce5e56a247f67091247984df2a01e` | `UD-IQ1_S` | `5` | `175,639,574,392` | `163.58 GiB` / `175.64 GB` |
| `unsloth` | `UD-IQ1_M` | `6` | `208,925,571,064` | `194.58 GiB` / `208.93 GB` |
| `unsloth` | `UD-IQ2_XXS` | `6` | `225,568,569,304` | `210.08 GiB` / `225.57 GB` |
| `unsloth` | `UD-IQ2_S` | `7` | `275,497,564,280` | `256.58 GiB` / `275.50 GB` |
| `unsloth` | `UD-Q2_K_XL` | `8` | `311,225,649,368` | `289.85 GiB` / `311.23 GB` |
| `unsloth` | `UD-IQ3_XXS` | `8` | `340,350,896,376` | `316.98 GiB` / `340.35 GB` |
| `unsloth` | `UD-Q3_K_XL` | `10` | `401,483,491,832` | `373.91 GiB` / `401.48 GB` |
| `unsloth` | `UD-Q4_K_XL` | `12` | `505,502,231,288` | `470.79 GiB` / `505.50 GB` |
| `ggml-org/Muse-Spark-Open-816B-A42B-GGUF @ ada96652107984f184027153a77ec250d67ed271` | `Q2_K` | `22` | `304,080,474,208` | `283.20 GiB` / `304.08 GB` |
| `ggml-org` | `Q4_K_S` | `22` | `470,069,227,350` | `437.79 GiB` / `470.07 GB` |
| `ggml-org` | `Q8_0` | `10` | `871,648,188,873` | `811.79 GiB` / `871.65 GB` |
| `ggml-org` | `BF16` | `22` | `1,640,264,556,374` | `1,527.62 GiB` / `1,640.26 GB` |

Plus `mmproj` (`Q8_0`: `2.18 GB`, `F16`/`BF16`: `4.10 GB`). Even `UD-IQ1_S` (`163.58 GiB`) exceeds both RTX 3050 Ti (`4 GB`) and Colab T4 (`15 GiB` VRAM / `51 GiB` RAM) by `>3×`; **`muse-spark` is strictly `HARDWARE_BLOCKED`** (synthetic graph unit test possible only after S2 adds the 6 primitives).

---

## 3. Recommended S1 / S2 Follow-Up & Schema Deltas (Not Edited in S0)

1. **`muse-glimmer` (S1/S2 candidate, ZERO-ABI):** Add `ArchKind::MuseGlimmer` (`RopeMode::Normal`, `attn_gate_kind=2`, `ResidualStyle::SandwichNorm`, `use_rope_layer = is_swa_layer`, `logit_scale`, `final_logit_softcap`) + `tok_norm_no_weight` + `post_norm_eps = 1e-8f`. Verify `llama4` vs `inkling2` pretokenizer handling on `ggml-org` vs `unsloth` checkpoints. Test on T4 High-RAM with `unsloth/Muse-Glimmer-1.5-30B-GGUF @ 3fd47b689ebdc2e160b537717cae869a85e1811a` `UD-IQ3_XXS` (`12.22 GiB`) or `UD-Q3_K_XL` (`13.15 GiB`), plus `dflash` once `enc.output_norm.weight` / `causal=false` / `mask_token_id` land.
2. **`muse-spark` (S2 spec-only, `HARDWARE_BLOCKED`):** Register as `HARDWARE_BLOCKED` in `compatibility-registry.json` (S2 refresh) with the 6 primitives listed in §2.2; defer real-model claims until multi-node / `>=256 GB` RAM host exists.
3. **Multimodal (`D-ABI-2`):** Track `muse-glimmer-1.5` vision projector and `muse-spark-audio` raw-waveform tower separately from text backbones (neither shares text-only ZERO-ABI readiness).
