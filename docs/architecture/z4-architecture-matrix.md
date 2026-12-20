# Zwaan Inference — Comprehensive Architecture Capability Matrix (v2.1, Z4.2)

> **Version:** `2.1` (`2026-12-20`)
> **Baseline:** `v0.1.0-alpha.5` (`c64b411`), pinned GGML/reference substrate `1579b02545274244eb159d204218d8dfab37baf0`
> **Branch:** `sprint/z4.2-hybrid-recurrent-state` (branched from `sprint/z4-native-architectures` @ `c64b411`)
> **Policy:** Support is tracked **independently** per model variant, backend, quantization format, tokenizer, KV mode, and execution feature. Synthetic graph parity alone is **never** advertised as full model support. No inference is made from marketing names or parameter counts; every architectural claim is grounded in actual GGUF headers or `1579b02/src/models/*.cpp`. Zero `libllama` in native execution.

## 1. Status Taxonomy (Exact 6 Labels)

| Label | Definition |
| --- | --- |
| `VERIFIED_REAL_MODEL` | Differential-tested on a real released GGUF checkpoint against pinned `llama.cpp` (`1579b02`) on the stated backend/KV/quant cell. |
| `VERIFIED_SYNTHETIC` | Forward parity verified on synthetic GGUF fixtures matching upstream tensor layouts; real-model GGUF verification not yet completed for this variant. |
| `IMPLEMENTED_UNVERIFIED` | Code path exists in `libzwaan_native_runtime` without a completed differential test on the target cell. |
| `PARTIAL` | Subset of required features works (e.g., dense supported while MoE is rejected, CPU/contig verified while PagedKV fails closed, or greedy matches while tokenizer differs). |
| `EXPERIMENTAL` | Research-only or quality-pending feature (e.g., `Q4_0` KV cache, tile-aligned contiguous KV sweeps). Not enabled as production default. |
| `UNSUPPORTED` | Explicitly fail-closed at validation time (or not yet implemented/present in `1579b02`). Zero silent fallback. |

## 2. Independent Feature & Backend Matrix (Current Verified Cells)

| Model Variant (Real GGUF) | `general.architecture` | CPU (`i5-11300H`) | CUDA `SM86` (RTX 3050 Ti) | CUDA `SM75` (Tesla T4) | Quant Verified | Native Tokenizer | Contig KV | Paged KV | Execution Features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5-0.5b-instruct` | `qwen2` | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (`0.000e+00` FA+STD) | `Q4_0` | `VERIFIED_REAL_MODEL` (`gpt2`/`qwen2`) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (`F16`/`Q8_0`; `Q4_0` `EXPERIMENTAL`) | Dense, QKV bias, Z1 batching, Z3 scheduler |
| `Qwen3-0.6B` | `qwen3` | `VERIFIED_REAL_MODEL` (`0.000e+00`*) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (`0.000e+00` FA+STD) | `Q4_0` | `PARTIAL` (`qwen2` BPE, no `qwen3`-specific audit) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (FA `0.000e+00`; STD matched-bs256 `0.000e+00`†) | Dense, per-head Q/K RMSNorm |
| `SmolLM2-135M-Instruct` | `llama` | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (`0.000e+00` FA+STD) | `Q4_0` | `UNSUPPORTED` (`llama-bpe` pre-tok pending `#54`) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` | Dense, Normal RoPE, GQA |
| `gemma-3-270m-it` | `gemma3` | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (`0.000e+00` FA+STD) | `Q4_0` | `UNSUPPORTED` (SPM pending `#54`) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (FA `0.000e+00`; STD matched-bs256 `0.000e+00`†) | Dense, 5:1 SWA, Q/K norm, sandwich norm, `sqrt(d)` embd scale |
| `olmoe-1b-7b-0924-instruct` | `olmoe` | `VERIFIED_REAL_MODEL` (`0.000e+00`) | `VERIFIED_REAL_MODEL` (`0.000e+00` FA+STD) | `VERIFIED_REAL_MODEL` (`0.000e+00` FA+STD) | `Q2_K` (mixed `Q2_K`/`Q3_K`/`Q6_K`/`F32`) | `UNSUPPORTED` (`olmo` pre-tok pending `#54`) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (FA `0.000e+00`; STD matched-bs256 `0.000e+00`†) | 64-exp / top-8 MoE, full-width Q/K norm, NeoX RoPE |
| `gemma-4-E4B-it` (4.7 GB) | `gemma4` (dense) | `VERIFIED_REAL_MODEL` (`0.000e+00` unpruned‡) | `PARTIAL` (partial offload `ngl=8` matched-`bs256` paged-vs-contig `0.000e+00`; `ngl=24` FA `15.06 tok/s`, `ngl=18` STD `12.49 tok/s`) | `UNSUPPORTED` / untested (fits T4 16 GB; not run in Z4.2) | `Q4_K_M` (mixed `Q4_K`/`Q5_K`/`Q6_K`/`BF16`/`F32`) | `VERIFIED_REAL_MODEL` (`gemma4` raw UTF-8 SPM-style BPE, `9/9`) | `VERIFIED_REAL_MODEL` (hetero 256/512 + 18 shared KV layers) | `VERIFIED_REAL_MODEL` (`#52`: CPU `0.000e+00`, SM86 `ngl=8` matched-`bs256` `0.000e+00`, `cross_shape bs16/256=2.519`, prefix seal/attach PASS; pre-shared pruning still open) | PLE, hetero SWA/full KV, `shared_kv_layers`, proportional `rope_freqs`, unscaled V RMSNorm, `layer_output_scale`, final softcap `30.0` |

- \*`Qwen3-0.6B` CPU root-cause **closed** in Z4.1b: Z4.1's `4.279e-01` diff was test-harness contamination (`llama.cpp` kept `Kcur_normed-0`/`Qcur_normed-0`/`Kcur-0` on `CUDA0` because `cp.offload_kqv` / `cp.op_offload` weren't forced `false`). With true CPU-vs-CPU, `repack=ON`, `repack=OFF`, and `CPU FA repack=OFF` are all **`0.000000e+00`**.
- †GPU Standard attention `paged_vs_contig` root-cause **closed** in Z4.1b: `NativeKvCache` pads `active_kv_pad` to `kKvPadQuantum = 256`, while `PagedKvCache` with `use_gpu_fa=false` used `block_size=16`. Matching `bs=256 / n_kv=256` collapses `Qwen3-0.6B`, `gemma-3-270m`, and `olmoe-1b-7b` GPU STD `paged_vs_contig` to **`0.000000e+00`**. No tolerances relaxed; FA not forced.
- ‡`gemma-4-E4B-it` CPU diff vs `llama.cpp` `prune_shared` prefill (`n_rows=1` vs `6` for layers 24–41) was `1.145` (`first_div=-1`, `16/16` greedy match). When `llama.cpp` runs unpruned (`eval_tokens_masked`, identical `n_rows=6`), **every layer `0..41` and all `1,572,864` logits match at `0.000000e+00`**. Pre-shared-layer pruning is tracked in `#52`.

## 3. Comprehensive Model-Family Coverage Matrix (Dependency-Ordered)

Every upstream file reference was audited directly in `scratch/llama.cpp-v240/src/models/*.cpp` (`1579b02`).

| Family | Variant / Arch | Upstream Ref (`1579b02`) | Observed Architectural Primitives | Support Status | Blocking Reusable Dependency Issue |
| --- | --- | --- | --- | --- | --- |
| **Qwen** | `qwen2` (dense) | `qwen2.cpp` (143L) | RMSNorm, NeoX RoPE, GQA, QKV bias, SwiGLU | `VERIFIED_REAL_MODEL` (`0.5B Q4_0`) | — |
| **Qwen** | `qwen2moe` | `qwen2moe.cpp` (183L) | `qwen2` + routed MoE (`norm_w=false`) + sigmoid shared exp | `VERIFIED_SYNTHETIC` | Real checkpoint test (`#26`) |
| **Qwen** | `qwen3` (dense) | `qwen3.cpp` (159L) | `qwen2` + per-head Q/K RMSNorm | `VERIFIED_REAL_MODEL` (`0.6B Q4_0`) | Tokenizer pre-tok audit (`#54`) |
| **Qwen** | `qwen3moe` | `qwen3moe.cpp` (165L) | `qwen3` + routed MoE (`norm_w=true`) | `VERIFIED_SYNTHETIC` | Real checkpoint test (`#26`) |
| **Qwen** | `qwen35`, `qwen35moe`, `qwen3next` | `qwen35*.cpp`, `qwen3next.cpp` | Hybrid DeltaNet/SSM + Gated Attn + IMRoPE/NeoX + MoE + O(1) atomic KV+recurrent state | `VERIFIED_SYNTHETIC` (CPU `0.000e+00`, SM86 & SM75 paged-vs-contig `0.000e+00`, 14-point prefix sweep PASS) | Real checkpoint test (`#27`), P3 MoE (`#28`) |
| **Qwen** | `qwen3.8` | _not in `1579b02`_ | Unverified — await released GGUF metadata | `UNSUPPORTED` | Checkpoint tracking (`#55`) |
| **Qwen** | `qwen4exp` (`Qwen4-35B-A3B`) | `qwen4exp.cpp` (1621L) | DeltaNet (sigmoid gate) + HyperConn + QSA + n-gram PLE dilated conv + IMRoPE + MoE | `VERIFIED_SYNTHETIC` (`3.651e-07` CPU, `2.660e-05` SM86, `0.000e+00` paged-vs-contig CPU/SM86/SM75); real 3-shard header validated (`40L: 30 recr + 10 qsa_attn, 63.09 MiB/seq`) | `n_ctx > indexer.top_k` (2048) fail-closed; 4 GB full execution deferred to Z4.3 (`#28`) |
| **Qwen** | `Qwen Flash Next` | _not in `1579b02`_ (`hy-v4-flash.cpp` exists — lineage unverified) | Unverified — do not infer from marketing name | `UNSUPPORTED` | Checkpoint tracking (`#55`) |
| **Gemma** | `gemma`, `gemma2` (dense) | `gemma.cpp`, `gemma2.cpp` | `sqrt(d)` embd, GeGLU, sandwich norm, softcap, SWA | `gemma2`: `VERIFIED_SYNTHETIC`; `gemma`: `UNSUPPORTED` | SPM tokenizer (`#54`), real model (`#26`) |
| **Gemma** | `gemma3` (dense), `gemma3n` | `gemma3.cpp`, `gemma3n.cpp` | 5:1 SWA, Q/K norm, `freq_base_swa=1e4`; `3n` adds PLE | `gemma3`: `VERIFIED_REAL_MODEL` (`270M Q4_0`); `gemma3n`: `UNSUPPORTED` | SPM tokenizer (`#54`), PLE reuse (`#52`) |
| **Gemma** | `gemma4` (dense: E2B/E4B/12B/31B) | `gemma4.cpp` (744L) | PLE, hetero 256/512 KV, `shared_kv_layers`, proportional `rope_freqs`, unscaled V norm, `layer_output_scale`, `gemma4` tok | `VERIFIED_REAL_MODEL` (`E4B` CPU contig & paged `0.000e+00`, SM86 `ngl=8` matched-`bs256` `0.000e+00`) | Pre-shared pruning & `head_count_kv` array (`#52`) |
| **Gemma** | `gemma4` (MoE: 26B-A4B) | `gemma4.cpp` (lines 383–452) | `gemma4` + parallel dense MLP + 128-exp GeGLU MoE + `head_count_kv` array | `UNSUPPORTED` (fail-closed) | P3 MoE streaming (`#28`), hetero KV array (`#52`) |
| **Llama** | `llama` (1/2/3/3.1/3.2 dense) | `llama.cpp` (232L) | RMSNorm, Normal RoPE, GQA, SwiGLU | `VERIFIED_REAL_MODEL` (`SmolLM2-135M Q4_0` only; Llama 3 not yet tested) | `llama-bpe`/SPM tokenizer (`#54`), Llama 3 real checkpoint (`#26`) |
| **Llama** | `llama` (MoE: Mixtral) | `llama.cpp` | `llama` + routed MoE (`norm_w=true`) | `VERIFIED_SYNTHETIC` | Real Mixtral checkpoint (`#26`) |
| **Llama** | `llama4` (MoE) | `llama4.cpp` (260L) | SWA/global, Q/K L2 norm, sigmoid post-top-k MoE, shared exp | `UNSUPPORTED` | Specialized MoE/norm primitives (`#53`) |
| **Mistral** | `mistral3`, `mistral4`, `mistral-large4` | `mistral3.cpp`, `mistral4.cpp`, `mistral-large4.cpp` | `mistral3`: MoE + LongRoPE; `large4`: MLA + SparseIdx + MoE | `UNSUPPORTED` (`mistral` v0.1–0.3 dense shares `llama`: `VERIFIED_SYNTHETIC`) | MLA (`#51`), LongRoPE/SparseIdx (`#53`) |
| **DeepSeek** | `deepseek`, `deepseek2`, `deepseek32`, `deepseek4`, `deepseek41` | `deepseek*.cpp` | `V2/3.2`: MLA + MoE + SparseIdx; `V4/4.1`: Sinks + SparseIdx + HyperConn/PLE + MoE | `UNSUPPORTED` (fail-closed on MLA) | MLA (`#51`), sinks/indexer (`#53`), HyperConn (`#55`) |
| **Inkling** | `inkling2`, `inkling2-loop` | `inkling2.cpp` (481L), `inkling2-loop.cpp` (127L) | ISWA + `shortconv_l_cache`, **relative-pos bias + log-scale (NO RoPE)**, QK clip, **SiTU**, padded vocab, MoE, looped blocks | `UNSUPPORTED` | ShortConv state (`#27`), rel-bias/SiTU (`#53`), looped blocks (`#55`) |
| **GPT-OSS** | `openai-moe` | `openai-moe.cpp` (161L) | SWA + **attention sinks**, **SwiGLU-OAI**, **MXFP4** (type 39), MoE | `UNSUPPORTED` (fail-closed) | MXFP4/sinks/SwiGLU-OAI (`#53`) |
| **Kimi** | `kimi-linear`, `kimi-k3`, `kimi-k31` | `kimi-*.cpp` | **MLA** + SSM/linear attn + SparseIdx + MoE | `UNSUPPORTED` (fail-closed on MLA) | MLA (`#51`), linear/SSM state (`#27`), SparseIdx (`#53`) |
| **GLM** | `glm4`, `glm4-moe`, `glm-dsa`, `glm5-next` | `glm*.cpp` | `glm4*`: post-norm + partial RoPE + MoE; `dsa/5`: MLA + SSM + SparseIdx + HyperConn | `UNSUPPORTED` | MLA (`#51`), SSM (`#27`), partial RoPE/SparseIdx (`#53`), HyperConn (`#55`) |
| **MiniMax** | `minimax-01`, `minimax-m2`, `minimax-m3` | `minimax-*.cpp` | `m2`: Q/K norm + biased MoE; `m3`: SwiGLU-OAI + SparseIdx + MoE | `UNSUPPORTED` | `#53` |
| **Phi** | `phi2`, `phi3`, `phimoe` | `phi*.cpp` | `phi2`: LayerNorm parallel; `phi3/moe`: fused QKV/gate_up, LongRoPE, SWA, MoE | `UNSUPPORTED` | LongRoPE/fused projections (`#53`) |
| **OLMo** | `olmo`, `olmo2` | `olmo.cpp`, `olmo2.cpp` | `olmo2`: post-norm, full-width Q/K norm, NeoX RoPE | `olmo2`: `VERIFIED_SYNTHETIC`; `olmo`: `UNSUPPORTED` | Real checkpoint (`#26`), `olmo` pre-tok (`#54`) |
| **OLMoE** | `olmoe` | `olmoe.cpp` (162L) | NeoX RoPE, full-width Q/K norm, 64-exp/top-8 SwiGLU MoE (`norm_w=false`) | `VERIFIED_REAL_MODEL` (`1B-7B Q2_K` CPU+SM86 `0.000e+00`) | `olmo` pre-tok (`#54`) |
| **Falcon** | `falcon`, `falcon-h1` | `falcon.cpp`, `falcon-h1.cpp` | `falcon`: LayerNorm + parallel attn/FFN; `h1`: hybrid Mamba2 + Attn | `UNSUPPORTED` | Parallel residual (`#53`), SSM state (`#27`) |
| **Granite** | `granite`, `granite-moe`, `granite-hybrid`, `granite-swa`, `granite-switch` | `granite*.cpp` | Scaled embd/attn/res, LongRoPE, Sinks, SSM, MoE | `UNSUPPORTED` | `#27`, `#53` |
| **Cohere** | `cohere2`, `cohere2moe` | `cohere2*.cpp` | Parallel residual, SWA + global, MoE, MTP | `UNSUPPORTED` | `#53` |
| **Nemotron** | `nemotron`, `nemotron-h`, `nemotron-h-moe` | `nemotron*.cpp` | Hybrid SSM/Mamba + Attn + MoE + MTP | `UNSUPPORTED` | `#27`, `#28` |
| **BitNet** | `bitnet` | `bitnet.cpp` (152L) | Ternary weights (`Q1_0`/`TQ1_0`/`TQ2_0`), sub-norm, `ReLU²` | `UNSUPPORTED` | `#37` (Z8 ternary + PPL gates) |
| **Mamba** | `mamba`, `mamba2` | `mamba*.cpp` | Pure SSM (`ggml_ssm_conv`, `ggml_ssm_scan`), O(1) state | `UNSUPPORTED` | `#27` (Z4.2 recurrent state) |
| **RWKV** | `rwkv6`, `rwkv7`, `arwkv7`, `rwkv6qwen2` | `rwkv*.cpp` | Pure/hybrid WKV (`ggml_rwkv_wkv6/7`), token-shift state | `UNSUPPORTED` | `#27` (Z4.2 recurrent state) |

## 4. Real-Model Verification Evidence (`Z4.1` + `Z4.1b`, `2026-12-20`)

Tool: `tools/validation/z4_arch_verify.cpp` (uncontended VRAM: frees pinned `llama.cpp 1579b02` reference before loading Zwaan native). `n_ctx=512`, `n_gen=16`, prompt `"The capital of France is"`.

| Model Variant | Arch Kind | Backend / Attn | Load (ms) | TTFT (ms) | Prefill tok/s | Decode tok/s | VRAM Δ (MiB) | KV (MiB) | `max_abs` vs `1579b02` | Greedy Match | Paged vs Contig |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-0.5b-instruct-q4_0` | `qwen2_dense` | CPU / STD | 22.85 | 33.85 | 147.69 | 60.59 | 0 | 6.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `qwen2.5-0.5b-instruct-q4_0` | `qwen2_dense` | SM86 / FA | 153.07 | 34.39 | 145.39 | 273.23 | 350 | 6.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `SmolLM2-135M-Instruct-Q4_0` | `llama_dense` | CPU / STD | 10.57 | 15.61 | 320.29 | 177.98 | 0 | 11.25 | `0.000e+00` | `16/16` | `0.000e+00` |
| `SmolLM2-135M-Instruct-Q4_0` | `llama_dense` | SM86 / FA | 52.00 | 38.98 | 128.28 | 482.74 | 102 | 11.25 | `0.000e+00` | `16/16` | `0.000e+00` |
| `Qwen3-0.6B-Q4_0` | `qwen3_dense` | CPU / STD (repack ON/OFF) | — | — | — | — | 0 | 56.0 | `0.000e+00`\* | `16/16` | `0.000e+00` |
| `Qwen3-0.6B-Q4_0` | `qwen3_dense` | SM86 / FA | 173.80 | 40.73 | 122.76 | 263.32 | 424 | 56.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `Qwen3-0.6B-Q4_0` | `qwen3_dense` | SM86 / STD | — | — | — | 186.31 | — | 56.0 | `0.000e+00` | `16/16` | `0.000e+00`† (bs256) |
| `gemma-3-270m-it-Q4_0` | `gemma3_dense` | CPU / STD | 25.32 | 19.67 | 305.02 | 93.78 | 0 | 9.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `gemma-3-270m-it-Q4_0` | `gemma3_dense` | SM86 / FA | 112.27 | 37.96 | 158.07 | 379.83 | 244 | 9.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `gemma-3-270m-it-Q4_0` | `gemma3_dense` | SM86 / STD | 113.49 | 33.44 | 179.42 | 308.55 | 244 | 9.0 | `0.000e+00` | `16/16` | `0.000e+00`† (bs256) |
| `olmoe-1b-7b-0924-instruct-q2_k` | `olmoe` | CPU / STD | 15.70 | 108.18 | 46.22 | 31.67 | 0 | 64.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `olmoe-1b-7b-0924-instruct-q2_k` | `olmoe` | SM86 / STD | 943.59 | 13.60 | 367.76 | 176.08 | 2496 | 64.0 | `0.000e+00` | `16/16` | `0.000e+00`† (bs256) |
| `olmoe-1b-7b-0924-instruct-q2_k` | `olmoe` | SM86 / FA | 944.46 | 11.77 | 424.91 | 212.28 | 2496 | 64.0 | `0.000e+00` | `16/16` | `0.000e+00` |
| `gemma-4-E4B-it-Q4_K_M` | `gemma4_dense` | CPU / STD (unpruned ref) | 59.39 | 322.37 | 18.61 | 9.07 | 0 | 28.0 | `0.000e+00`‡ | `16/16` | `UNSUPPORTED` |
| `gemma-4-E4B-it-Q4_K_M` | `gemma4_dense` | SM86 / STD (`ngl=18`) | 438.75 | 208.46 | 28.78 | 12.49 | 1156 | 28.0 | `1.838` (pruned ref) | `4/4` | `UNSUPPORTED` |
| `gemma-4-E4B-it-Q4_K_M` | `gemma4_dense` | SM86 / FA (`ngl=24`) | — | — | — | 15.06 | 1500 | 28.0 | — | `4/4` | `UNSUPPORTED` |

### 4.1 Colab Tesla T4 (`SM75`, 15360 MiB, driver `580.82.07`, CUDA `13.0`) Verification (`2026-12-20`)

Session `z41b-t4` terminated cleanly (`No active sessions found`, `1.85 CU` spent). Gates: `exports=47`, `ZERO_FORBIDDEN` deps, `test_zwaan_c99_abi` PASS, `test_zwaan_z4_architectures` **`259/259`**, `test_zwaan_native_z1` **`332/332`** (`B=1x4` `252.0 tok/s`, `B=4` `813.4 tok/s`), `test_zwaan_z2_integration` **`1043/1043`** (`0.000e+00` all 7 CPU+CUDA parity cells).

| Model Variant (`SM75` T4) | Attn | Load (ms) | TTFT (ms) | Prefill tok/s | Decode tok/s | VRAM Δ (MiB) | `max_abs` vs `1579b02` | Greedy | FA Paged vs Contig |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-0.5b-instruct-q4_0` | STD | 134.8 | 9.55 | 523.4 | 185.8 | 350 | `0.000e+00` | `16/16` | (bs16/256: `0.413`) |
| `qwen2.5-0.5b-instruct-q4_0` | FA | 164.2 | 7.81 | 640.5 | 239.3 | 350 | `0.000e+00` | `16/16` | `0.000e+00` |
| `SmolLM2-135M-Instruct-Q4_0` | STD | 46.5 | 7.52 | 665.0 | 233.8 | 102 | `0.000e+00` | `16/16` | (bs16/256: `0.619`) |
| `SmolLM2-135M-Instruct-Q4_0` | FA | 45.6 | 5.41 | 923.9 | 347.6 | 102 | `0.000e+00` | `16/16` | `0.000e+00` |
| `Qwen3-0.6B-Q4_0` | STD | 173.6 | 12.62 | 396.3 | 134.4 | 426 | `0.000e+00` | `16/16` | (bs16/256: `0.376`) |
| `Qwen3-0.6B-Q4_0` | FA | 178.6 | 7.56 | 661.8 | 241.0 | 424 | `0.000e+00` | `16/16` | `0.000e+00` |
| `gemma-3-270m-it-Q4_0` | STD | 106.9 | 6.90 | 869.9 | 242.4 | 244 | `0.000e+00` | `16/16` | (bs16/256: `1.086`) |
| `gemma-3-270m-it-Q4_0` | FA | 108.0 | 5.69 | 1053.7 | 315.6 | 244 | `0.000e+00` | `16/16` | `0.000e+00` |
| `olmoe-1b-7b-0924-instruct-q2_k` | STD | 786.9 | 13.27 | 376.8 | 197.7 | 2496 | `0.000e+00` | `16/16` | (bs16/256: `0.186`) |
| `olmoe-1b-7b-0924-instruct-q2_k` | FA | 734.0 | 12.05 | 415.1 | 235.4 | 2496 | `0.000e+00` | `16/16` | `0.000e+00` |

## 4.2 Z4.2 Hybrid, Recurrent State & `#52` Hetero PagedKV Evidence (`2026-12-20`)

Suites: `tests/cpp/test_zwaan_z4_hybrid.cpp` (linked against `llama.cpp 1579b02` differential oracle on CPU/SM86; **SM75 runs native parity only** — `paged vs contig`, empirical prefix sweep, and lifecycle checks, NOT independent `1579b02` oracle differential) and `tests/cpp/test_zwaan_z4_hetero_kv.cpp`.

| Variant / Suite | Backend | Differential vs `1579b02` (CPU/SM86 matched shape) | Native Paged vs Contig (`bs16` / `bs256`) | State Bytes / Seq | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `qwen35_fused` (`IMRoPE`, fused `qkvz`/`ba`) | CPU / SM86 / SM75\* | CPU `0.000e+00`, SM86 `3.890e-04` | `0.000e+00` / `0.000e+00` (all 3) | `9,600 B` | KV allocates `1/4` layers only (`3/4` recurrent skipped) |
| `qwen35_sep` (`IMRoPE`, sep `qkv`/`gate`/`beta`/`alpha`) | CPU / SM86 / SM75\* | CPU `0.000e+00`, SM86 `3.890e-04` | `0.000e+00` / `0.000e+00` (all 3) | `9,600 B` | Exact parity across layouts |
| `qwen35moe` (`IMRoPE`, MoE + shared exp) | CPU / SM86 / SM75\* | CPU `0.000e+00`, SM86 `6.769e-04` | `0.000e+00` / `0.000e+00` (all 3) | `9,600 B` | CPU/SM86/SM75 batch-perm exact `0.0` |
| `qwen3next_gqa` (`NeoX`, legacy `ssm_in`, interleaved `ssm_ba`, GQA) | CPU / SM86 / SM75\* | CPU `0.000e+00`, SM86 `6.647e-04` | `0.000e+00` / `0.000e+00` (all 3) | `16,896 B` | `n_k=2, n_v=4` repeat interleave |
| `qwen4exp_full` (`IMRoPE`, HC=4, QSA, PLE dilated conv, sigmoid GDN gate) | CPU / SM86 / SM75\* | CPU `3.651e-07`, SM86 `2.660e-05` | `0.000e+00` / `0.000e+00` (all 3) | `18,816 B` | Real 3-shard `Qwen4-35B-A3B` header: `40L` (`30 recr + 10 qsa_attn`), `63.09 MiB/seq`; `n_ctx > 2048` fail-closed |
| Empirical Prefix Sweep (14 lengths: `1..800`, incl. `783/784/785`) | CPU / SM86 / SM75\* | — | — | — | CPU `0.000e+00`, SM86 `2.231e-05`, SM75 `1.892e-06` (`cs_sealed` exact on all 14; zero hardcoded `784`) |
| `qwen35-8L` Telemetry (`128` prefill + `16` decode) | CPU (`i5-11300H`) | — | `F32/F16=0.000e+00` | `448,512 B` | `prefill_128=12.87 ms` (`9,949 tok/s`), `decode=400.2 tok/s` |
| `qwen35-8L` Telemetry (`128` prefill + `16` decode) | SM86 (RTX 3050 Ti) | — | `F32/F16=0.000e+00` | `448,512 B` | `prefill_128=4.32 ms` (`29,648 tok/s`), `decode=375.9 tok/s`, `D2H=3.78 ms`, `H2D=4.41 ms` |
| `qwen35-8L` Telemetry (`128` prefill + `16` decode) | SM75 (Tesla T4) | — | `F32/F16=0.000e+00` | `448,512 B` | `prefill_128=6.49 ms` (`19,710 tok/s`), `decode=337.7 tok/s`, `D2H=3.31 ms`, `H2D=3.80 ms` |
| `#52` `gemma-4-E4B-it-Q4_K_M` (`paged_kv=true`, `owns=24, alias=18`) | CPU / SM86 (`ngl=8`) | `cross_shape` pruned ref: CPU `1.315`, SM86 `2.158` | CPU `0.000e+00`; SM86 `bs16=2.519` (cross-shape), `bs256=0.000e+00` (matched) | `29,360,128 B` KV | Hetero prefix seal/attach PASS; pre-shared pruning remains open |

Colab Tesla T4 (`SM75\*`, `15360 MiB`, driver `580.82.07`): reused verified `#57` `0.1.0a5` substrate (`3.65 s`, CUDA substrate NOT recompiled, `cu12` runtime resolved from `ldd`), rebuilt candidate engine in `53.46 s`, `47` C99 ABI exports, `ZERO_FORBIDDEN` deps, `backend=cuda devices=2`, `Z4.1 264/264`, `Z4.2_hybrid 515/515`, `Z4.2_telemetry 24/24`. Session `z42-t4` terminated cleanly (`No active sessions found`, `0.08 CU` spent, balance `3823.08 CU`). \*SM75 Z4.2 cells are **native parity** (`paged vs contig`, prefix sweep, lifecycle), not independent `1579b02` oracle differential.

Local sanitizers: `ASan+UBSan` CPU `test_zwaan_z4_hybrid` **`268/268 PASS`** (`0` errors); `compute-sanitizer --tool memcheck` SM86 **`0` memory errors** (`18` recoverable `cudaErrorGraphExecUpdateFailure` error `910` update-rejection notices inside `ggml_cuda_graph_launch_chunk` — `ggml-cuda.cu:3296-3309` clears the sticky error, destroys the old exec, and re-instantiates cleanly; any other status triggers `GGML_ASSERT(stat == cudaSuccess)`).

Z4.2 Closure Audit Notes (`2026-12-20`):
- **SM75 post-audit validation status:** `PENDING` (Colab T4 HTTP 503 capacity failure on 2026-12-20; `0` active sessions, `3823.08 CU` unchanged). Previous `ea1dcb6` SM75 results do **not** validate this post-audit commit; rerun required when T4 capacity is available via `#57` substrate reuse.
- **QSA long-context (`n_ctx > indexer.top_k`):** Intentionally fail-closed in `Qwen2Runner::create`. Full `n_ctx > 2048` Qwen4 requires wiring per-layer `qsa_kpool` slabs in `Qwen2Runner::create`, `llm_graph_input_kpool` inputs (`pool_cells`/`pool_idxs`/`pool_mask`/`tail_idxs`/`new_pool_*`), `indexer` Q/K+norm+IMRoPE scoring, `ggml_top_k` + `ggml_top_k_mask`, and `attn_semantics.qsa_enabled = true`.
- **Recurrent checkpoint admission & memory growth:** `max_checkpoint_bytes` defaults to `256 MiB` (`max_checkpoints=16`); on `Qwen4-35B-A3B` (`63.09 MiB/seq`) that caps host checkpoint retention at 4 checkpoints (LRU-evicted). Note: `eval_batch` takes a snapshot per group in addition to `prepare_batch_write` tx backups when `enable_tx_backups=true` (double-backup in RAM; acceptable for small fixtures, candidate for dedup in Z4.3).

## 5. GitHub Roadmap Mapping (Reusable Architectural Dependencies)

- **#26** — Umbrella: Native MoE & multi-architecture graphs (Z4.1/Z4.1b/Z4.2 active)
- **#27** — Z4.2: Hybrid & recurrent state (`DeltaNet`, `SSM`, `ShortConv`, `RWKV`) + reuse boundaries (Qwen DeltaNet/HC/QSA/PLE implemented & verified synthetic; real Qwen4-35B execution deferred to Z4.3 `#28`)
- **#28** — Z4.3: Native P3 layer-major MoE streaming & S1/K1 tiers (interfaces prepared in `zwaan_moe_streaming.h`; NOT yet implemented)
- **#35 / #36** — Upstream GGML CUDA kernel caveats (`fattn-mma-f16` FP16 accum, MMQ `initcheck`)
- **#37** — Z8: Ternary/BitNet, template gates & `Q4_0` KV quality
- **#51** — MLA compressed latent KV & decoupled RoPE
- **#52** — Heterogeneous per-layer KV in `PagedKvCache` & shared-KV token pruning
- **#53** — Specialized attention/activation/RoPE primitives (MXFP4, sinks, SwiGLU-OAI, LongRoPE, relative bias/SiTU, sparse indexer, parallel residual)
- **#54** — Multi-family tokenizer & chat-template parity (SPM, `gemma4`, `llama-bpe`, `olmo`, etc.)
- **#55** — Looped/hyper-connection graph primitives & unverified checkpoint tracking (`Qwen 3.8`, `Flash Next`, `Inkling2-Loop`)
