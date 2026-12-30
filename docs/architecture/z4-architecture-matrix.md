# Zwaan Inference — Comprehensive Architecture Capability Matrix (v2.3, Z4.3b)

> **Historical snapshot — superseded:** Retained unchanged for Z4.3b provenance (`2026-12-20`). For current architecture and hardware verification status, see [`compatibility-registry.json`](compatibility-registry.json), [`z8-capability-matrix.md`](z8-capability-matrix.md), and [`../hardware/compatibility.md`](../hardware/compatibility.md).

> **Version:** `2.3` (`2026-12-20`)
> **Baseline:** `v0.1.0-alpha.5` (`c64b411`), Z4.2 audited `f74e845527e15a16554bc53bdb612293358bf38e`, Z4.3 `851f4ad79cc61c3acb91428f0cc3e9774db33d7c`, Z4.3b correctness closure on `sprint/z4.3-native-moe-streaming`, pinned GGML/reference substrate `1579b02545274244eb159d204218d8dfab37baf0`
> **Branch:** `sprint/z4.3-native-moe-streaming` (branched from `sprint/z4.2-hybrid-recurrent-state` @ `f74e845`)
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
| `olmoe-1b-7b-0924-instruct` | `olmoe` | `VERIFIED_REAL_MODEL` (`0.000e+00`) | `VERIFIED_REAL_MODEL` (`0.000e+00` full; Z4.3 `Mixed` `146.94`/`40.90 t/s`, `16/16` vs oracle) | `VERIFIED_REAL_MODEL` (`0.000e+00` FA+STD) | `Q2_K` (mixed `Q2_K`/`Q3_K`/`Q6_K`/`F32`) | `UNSUPPORTED` (`olmo` pre-tok pending `#54`) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (FA `0.000e+00`; STD matched-bs256 `0.000e+00`†) | 64-exp / top-8 MoE, full-width Q/K norm, NeoX RoPE, Z4.3 layer-major streaming |
| `gemma-4-E4B-it` (4.7 GB) | `gemma4` (dense) | `VERIFIED_REAL_MODEL` (`0.000e+00` unpruned‡) | `PARTIAL` (partial offload `ngl=8` matched-`bs256` paged-vs-contig `0.000e+00`; `ngl=24` FA `15.06 tok/s`, `ngl=18` STD `12.49 tok/s`) | `UNSUPPORTED` / untested (fits T4 16 GB; not run in Z4.3) | `Q4_K_M` (mixed `Q4_K`/`Q5_K`/`Q6_K`/`BF16`/`F32`) | `VERIFIED_REAL_MODEL` (`gemma4` raw UTF-8 SPM-style BPE, `9/9`) | `VERIFIED_REAL_MODEL` (hetero 256/512 + 18 shared KV layers) | `VERIFIED_REAL_MODEL` (`#52`: CPU `0.000e+00`, SM86 `ngl=8` matched-`bs256` `0.000e+00`, `cross_shape bs16/256=2.519`, prefix seal/attach PASS; pre-shared pruning still open) | PLE, hetero SWA/full KV, `shared_kv_layers`, proportional `rope_freqs`, unscaled V RMSNorm, `layer_output_scale`, final softcap `30.0` |
| `gemma-4-26B_q4_0-it` (14 GB) | `gemma4` (MoE) | `VERIFIED_REAL_MODEL` (**`0.000000e+00`** vs `1579b02` plain CPU, 30/30 layers, 262,144 logits, `8/8` free-run§) | `PARTIAL` (all 3 Z4.3 modes match internally `cos=0.999985`, `Mixed` `26.17`/`19.89 t/s`; `pp=128` vs CPU oracle `cos=0.988668`) | `IMPLEMENTED_UNVERIFIED` (synthetic arch suite passes; real 14 GB checkpoint not run on T4) | `Q4_0` (mixed `Q4_0`/`Q6_K`/`F32`) | `VERIFIED_REAL_MODEL` (`gemma4`) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (`head_count_kv` array `[8..2]`) | Dual parallel dense+128-exp GeGLU MoE, `ffn_gate_inp.scale`, `ffn_down_exps.scale` (`ggml_mul_mat_id_ext`), Z4.3 streaming |
| `Qwen3.5-0.8B-Q4_0` (537 MB) | `qwen35` (dense hybrid) | `VERIFIED_REAL_MODEL` (`0.000000e+00`, `16/16` greedy, `paged_vs_contig=0.000e+00`) | `VERIFIED_REAL_MODEL` (FA `0.000e+00`, STD `0.000e+00`, `16/16` greedy) | `VERIFIED_SYNTHETIC` (real checkpoint not run on T4) | `Q4_0` | `PARTIAL` (`qwen2` BPE) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (FA `0.000e+00`; STD cross-shape `bs16/256=2.454e-01`) | 24L (18 DeltaNet + 6 Gated Attn), `IMRoPE [11,11,10,0]`, O(1) recurrent state |
| `Qwen4-35B-A3B-Q4_K_M` (31.6 GB, 3 shards) | `qwen4exp` | `VERIFIED_REAL_MODEL` (3-shard load, lazy `IQ4_NL` PLE mmap) | `VERIFIED_REAL_MODEL` (`ngl=40`, `qsa=1`, `n_ctx=4096`: all 3 modes + `ORACLE-CPU-PURE` `8/8` exact greedy, `Mixed` `9.63`/`4.33 t/s`, `QSA` ctx `2K..32K` alloc PASS) | `VERIFIED_SYNTHETIC` (QSA `2K..32K` & hybrid `314/314` native parity on T4; real 31.6 GB checkpoint not run on T4) | `Q4_K_M` (mixed `Q4_K`/`Q8_0`/`IQ4_NL`/`BF16`/`F32`) | `VERIFIED_REAL_MODEL` (`gpt2`/`qwen4`) | `VERIFIED_REAL_MODEL` | `VERIFIED_REAL_MODEL` (`10` QSA attn + `30` recr skipped, `63.09 MiB/seq`) | DeltaNet + HC=4 + QSA (`kpool=4`, `top_k=2048`) + PLE dilated conv + IMRoPE + 256-exp MoE + Z4.3 streaming |

- \*`Qwen3-0.6B` CPU root-cause **closed** in Z4.1b: Z4.1's `4.279e-01` diff was test-harness contamination (`llama.cpp` kept `Kcur_normed-0`/`Qcur_normed-0`/`Kcur-0` on `CUDA0` because `cp.offload_kqv` / `cp.op_offload` weren't forced `false`). With true CPU-vs-CPU, `repack=ON`, `repack=OFF`, and `CPU FA repack=OFF` are all **`0.000000e+00`**.
- †GPU Standard attention `paged_vs_contig` root-cause **closed** in Z4.1b: `NativeKvCache` pads `active_kv_pad` to `kKvPadQuantum = 256`, while `PagedKvCache` with `use_gpu_fa=false` used `block_size=16`. Matching `bs=256 / n_kv=256` collapses `Qwen3-0.6B`, `gemma-3-270m`, and `olmoe-1b-7b` GPU STD `paged_vs_contig` to **`0.000000e+00`**. No tolerances relaxed; FA not forced.
- ‡`gemma-4-E4B-it` CPU diff vs `llama.cpp` `prune_shared` prefill (`n_rows=1` vs `6` for layers 24–41) was `1.145` (`first_div=-1`, `16/16` greedy match). When `llama.cpp` runs unpruned (`eval_tokens_masked`, identical `n_rows=6`), **every layer `0..41` and all `1,572,864` logits match at `0.000000e+00`**. Pre-shared-layer pruning is tracked in `#52`.
- §`gemma-4-26B_q4_0-it` CPU-vs-CPU root-cause **closed** in Z4.3b: Z4.3's `7.436e-01` residual (`greedy_prefix=2/4`) was `mp.use_extra_bufts=true` in the oracle harness (`llama.cpp` repacked `Q4_0` weights to `CPU_REPACK`, while Zwaan uses plain `CPU` mmap buffers). With matched `use_extra_bufts=false`, all 30 layers, all `262,144` logits, and `8/8` free-running tokens match at **`0.000000e+00`**. Zero Gemma4 graph bug.

## 3. Comprehensive Model-Family Coverage Matrix (Dependency-Ordered)

Every upstream file reference was audited directly in `scratch/llama.cpp-v240/src/models/*.cpp` (`1579b02`).

| Family | Variant / Arch | Upstream Ref (`1579b02`) | Observed Architectural Primitives | Support Status | Blocking Reusable Dependency Issue |
| --- | --- | --- | --- | --- | --- |
| **Qwen** | `qwen2` (dense) | `qwen2.cpp` (143L) | RMSNorm, NeoX RoPE, GQA, QKV bias, SwiGLU | `VERIFIED_REAL_MODEL` (`0.5B Q4_0`) | — |
| **Qwen** | `qwen2moe` | `qwen2moe.cpp` (183L) | `qwen2` + routed MoE (`norm_w=false`) + sigmoid shared exp | `VERIFIED_SYNTHETIC` | Real checkpoint test (`#26`) |
| **Qwen** | `qwen3` (dense) | `qwen3.cpp` (159L) | `qwen2` + per-head Q/K RMSNorm | `VERIFIED_REAL_MODEL` (`0.6B Q4_0`) | Tokenizer pre-tok audit (`#54`) |
| **Qwen** | `qwen3moe` | `qwen3moe.cpp` (165L) | `qwen3` + routed MoE (`norm_w=true`) | `VERIFIED_SYNTHETIC` | Real checkpoint test (`#26`) |
| **Qwen** | `qwen35` (dense) | `qwen35.cpp` | Hybrid DeltaNet + Gated Attn + IMRoPE `[11,11,10,0]` + O(1) atomic KV+recurrent state | `VERIFIED_REAL_MODEL` (`Qwen3.5-0.8B-Q4_0`: CPU, SM86 FA, SM86 STD all `0.000e+00`, `16/16` greedy) | SM75 real-checkpoint run |
| **Qwen** | `qwen35moe`, `qwen3next` | `qwen35moe.cpp`, `qwen3next.cpp` | Hybrid DeltaNet/SSM + Gated Attn + IMRoPE/NeoX + MoE + O(1) atomic KV+recurrent state | `VERIFIED_SYNTHETIC` (no small official `Qwen3-Next` GGUF; only `80B-A3B` exists) | Real checkpoint test (`#27`), P3 MoE (`#28`) |
| **Qwen** | `qwen3.8` | _not in `1579b02`_ | Unverified — await released GGUF metadata | `UNSUPPORTED` | Checkpoint tracking (`#55`) |
| **Qwen** | `qwen4exp` (`Qwen4-35B-A3B`) | `qwen4exp.cpp` (1621L) | DeltaNet (sigmoid gate) + HyperConn + QSA + n-gram PLE dilated conv + IMRoPE + MoE | `VERIFIED_REAL_MODEL` (`ngl=40`, `qsa=1`, `n_ctx=4096`: `8/8` exact greedy vs `1579b02` CPU oracle, `Mixed` `9.63`/`4.33 t/s`, QSA `2K..32K` alloc PASS; SM75 synthetic QSA `92/92`) | `CpuExperts` prefill split optimization (`#29`), real checkpoint SM75 run |
| **Qwen** | `Qwen Flash Next` | _not in `1579b02`_ (`hy-v4-flash.cpp` exists — lineage unverified) | Unverified — do not infer from marketing name | `UNSUPPORTED` | Checkpoint tracking (`#55`) |
| **Gemma** | `gemma`, `gemma2` (dense) | `gemma.cpp`, `gemma2.cpp` | `sqrt(d)` embd, GeGLU, sandwich norm, softcap, SWA | `gemma2`: `VERIFIED_SYNTHETIC`; `gemma`: `UNSUPPORTED` | SPM tokenizer (`#54`), real model (`#26`) |
| **Gemma** | `gemma3` (dense), `gemma3n` | `gemma3.cpp`, `gemma3n.cpp` | 5:1 SWA, Q/K norm, `freq_base_swa=1e4`; `3n` adds PLE | `gemma3`: `VERIFIED_REAL_MODEL` (`270M Q4_0`); `gemma3n`: `UNSUPPORTED` | SPM tokenizer (`#54`), PLE reuse (`#52`) |
| **Gemma** | `gemma4` (dense: E2B/E4B/12B/31B) | `gemma4.cpp` (744L) | PLE, hetero 256/512 KV, `shared_kv_layers`, proportional `rope_freqs`, unscaled V norm, `layer_output_scale`, `gemma4` tok | `VERIFIED_REAL_MODEL` (`E4B` CPU contig & paged `0.000e+00`, SM86 `ngl=8` matched-`bs256` `0.000e+00`) | Pre-shared pruning (`#52`) |
| **Gemma** | `gemma4` (MoE: 26B-A4B) | `gemma4.cpp` (lines 383–452) | `gemma4` + parallel dense MLP + 128-exp GeGLU MoE + `head_count_kv` array + `ffn_down_exps.scale` | `VERIFIED_REAL_MODEL` CPU (`0.000000e+00` matched `use_extra_bufts=false`, `8/8` free-run§); SM86 `PARTIAL` (`Mixed` `26.17`/`19.89 t/s`, modes match `cos=0.999985`) | Real checkpoint SM75 run |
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
- **Recurrent checkpoint admission & memory growth:** `max_checkpoint_bytes` defaults to `256 MiB` (`max_checkpoints=16`); on `Qwen4-35B-A3B` (`63.09 MiB/seq`) that caps host checkpoint retention at 4 checkpoints (LRU-evicted). Single-ubatch `eval_batch` double-backup was eliminated in Z4.3 (`skip_tx_backups=true` when `pre_snaps` active).

## 4.3 Z4.3 Native Layer-Major MoE Streaming, Real Large Models & Long-Context QSA (`2026-12-20`)

Commit: `851f4ad79cc61c3acb91428f0cc3e9774db33d7c` on `sprint/z4.3-native-moe-streaming` (`47` C99 ABI exports, zero `libllama` dependency).
Local HW: RTX 3050 Ti Laptop GPU (`3792 MiB` usable CUDA, PCIe Gen3 x4 `~3.1 GB/s`), `31 GiB` DDR4, `i5-11300H` (`4P/8T`).
No `Qwen3.5`/`Qwen3-Next` GGUF exists on disk (only HF safetensors `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B`).

### Real-Model Matched Benchmarks (`tests/cpp/bench_zwaan_z43.cpp`, warm unless noted)

| Model (`ctx / pp / gen / ngl`) | Mode | Prefill (`t/s`) | Decode (`t/s`) | H2D (`MiB` / `MB/tok`) | Eff BW (`GB/s`) | Wait (`ms`) | RSS / HWM (`MiB`) | Parity / Greedy vs Base or Oracle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `OLMoE-1B-7B-Q2_K` (`512/128/16/99`) | `CpuExperts` | 20.42 | 29.61 | 0 | — | — | 2808 / 2808 | Base |
| `OLMoE-1B-7B-Q2_K` (`512/128/16/99`) | `GpuStreamLM` | 146.85 | 1.32 | 35584.0 / 248.8 | 3.23 | 0.49 | 3157 / 3158 | `cos=0.999991`, `max_abs=9.927e-02`, exact `gen` |
| `OLMoE-1B-7B-Q2_K` (`512/128/16/99`) | `Mixed` | **146.94** | **40.90** | 2224.0 / 15.6 | 2.69 | 0.05 | 3158 / 3158 | `cos=0.999991`, exact `gen` |
| `OLMoE-1B-7B-Q2_K` (`512/128/16/0`) | `ORACLE-CPU-PURE` | 79.12 | 41.52 | 0 | — | — | 3230 | `cos=0.999215`, `16/16` greedy |
| `OLMoE-1B-7B-Q2_K` (`512/128/16/99`) | `ORACLE-ARGUS-HYBRID` | 6397.96 | 190.82 | 0 (fits VRAM) | — | — | 707 | `cos=0.999741`, `16/16` greedy |
| `Gemma4-26B-A4B-Q4_0` (`512/128/16/99`) | `CpuExperts` | 3.36 | 1.20 | 0 | — | — | 9872 / 9894 | Base |
| `Gemma4-26B-A4B-Q4_0` (`512/128/16/99`) | `GpuStreamLM` | 13.84 | 0.24 | 196020.2 / 1370.8 | 2.94 | 0.91 | 13754 / 13754 | `cos=0.999985`, `max_abs=7.553e-02`, exact `gen` |
| `Gemma4-26B-A4B-Q4_0` (`512/128/16/99`) | `Mixed` | **26.17** | **19.89** | 12251.3 / 85.7 | 2.63 | 0.09 | 13750 / 13753 | `cos=0.999985`, exact `gen` |
| `Gemma4-26B-A4B-Q4_0` (`512/128/16/0`) | `ORACLE-CPU-PURE` | 24.45 | 9.45 | 0 | — | — | 14899 | vs `ngl=99`: `cos=0.988668`, `0/16`; CPU-vs-CPU (`pp=20`): `cos=0.999739`, `max_abs=7.436e-01`, `2/4` |
| `Qwen4-35B-A3B-Q4_K_M` (`4096/64/8/40`) | `CpuExperts` | 1.64 | 3.99 | 0 | — | — | 18379 / 18438 | Base (`qsa=1`, cold pp=19 was `0.14 t/s`, cold pp=64 was `0.21 t/s`) |
| `Qwen4-35B-A3B-Q4_K_M` (`4096/64/8/40`) | `GpuStreamLM` | 8.53 | 0.16 | 138240.0 / 1947.0 | 3.04 | 0.72 | 19614 / 19673 | `cos=0.999981`, `max_abs=7.678e-02`, exact `gen` |
| `Qwen4-35B-A3B-Q4_K_M` (`4096/64/8/40`) | `Mixed` | **9.63** | **4.33** | 17280.0 / 243.4 | 2.81 | 0.13 | 19614 / 19674 | `cos=0.999981`, exact `gen` |
| `Qwen4-35B-A3B-Q4_K_M` (`4096/64/8/0`) | `ORACLE-CPU-PURE` | 24.83 | 7.54 | 0 | — | — | 21703 | `cos=0.994044`, `max_abs=2.524e+00`, **`8/8` exact greedy** (`" pooling affect mixture-of-experts inference throughput"`) |

Aspirational targets (`35–40 tok/s` decode, `500+ tok/s` prefill on `Qwen4-35B-A3B`) are **NOT met** on PCIe Gen3 x4 + 4 GB VRAM; streaming all 17.3 GiB of experts hits the ~3.04 GB/s PCIe wall (`5.8 s/chunk`), and `CpuExperts` prefill suffers CUDA↔CPU split overhead vs pure-CPU `splits=1`.

### Real-Model Expert Routing Telemetry (`ffn_moe_topk-*`)

| Model | Layers | Events | Avg Slots / Ev | Avg Unique / Ev (% of E) | Touched | Top-10% Mass | Prev-Step Reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OLMoE-1B-7B-Q2_K` (`E=64, k=8`) | 16 | 256 | 67.5 | 11.3 (`17.6%`) | 96.9% | 15.7% | 53.2% |
| `Gemma4-26B-A4B-Q4_0` (`E=128, k=8`) | 30 | 480 | 69.4 | 15.2 (`11.9%`) | 97.4% | 18.0% | 53.6% |
| `Qwen4-35B-A3B-Q4_K_M` (`E=256, k=8`) | 40 | 320 | 69.4 | 38.2 (`14.9%`) | 97.9% | 19.2% | 46.2% |

### Long-Context QSA, Fail-Closed Admission & Regressions

- **QSA real `Qwen4-35B-A3B-Q4_K_M` (`ngl=40`) sweep:** `2048` (`qsa=0`, `kv=40 MiB`, `recr=63.1 MiB`, `ws=204.0 MiB`), `4096` (`qsa=1`, `kv=80 MiB`, `kpool=40 MiB`), `8192` (`kv=160`, `kpool=80`), `16384` (`kv=320`, `kpool=160`), `32768` (`kv=640`, `kpool=320`, `recr=63.1 MiB` constant O(1), `ws=205.9 MiB`).
- **QSA oracle parity (CPU, `n_ctx=64, prompt=48, top_k=16, kpool=4`):** `max_abs=1.969e-04`, `argmax zw=28 ref=28`. Exact boundary: `15/16 -> qsa=0`, `17/64/256/2048 -> qsa=1`.
- **Fail-closed budget:** `Qwen4-35B-A3B` at `ngl=99` (`free=687 MiB`, usable `431 MiB`) cleanly rejected `864 MiB` 2-slot ring; explicit `ngl=40` frees `1080 MiB` (`tok_embd` + `output` on CPU) so `GpuStreamLM`/`Mixed` run cleanly.
- **Local suites (CPU + SM86):** `test_zwaan_c99_abi` PASS, `test_zwaan_z4_architectures` **`264/264`**, `test_zwaan_z4_hybrid` **`329/329`**, `test_zwaan_z4_hetero_kv --gpu` **`50/50`**, `test_zwaan_z43_moe_qsa --only-qsa --only-olmoe --oracle` **`22/22`**, `test_zwaan_native_z1` **`332/332`**, `test_zwaan_z2_integration` **`1043/1043`** (`0.000e+00` all 10 cells), `compute-sanitizer --tool memcheck` QSA CPU+SM86 **`94/94, 0 errors`**, Rust workspace **`64/64`** (`2 ignored`), Python validation/hygiene **`48/48`**.
- **Colab Tesla T4 (`SM75`, `z43-t4`, commit `851f4ad`):** reused `#57` `0.1.0a5` substrate (`4.43 s`, zero CUDA recompile), built engine in `66.07 s`, `exports=47`, `zero_libllama=True`. Gates (native parity, no `libllama` oracle on T4): `test_zwaan_c99_abi` PASS, `test_zwaan_z4_architectures` **`264/264`**, `test_zwaan_z4_hybrid` **`314/314`** (`prefix=0.000e+00`), `test_zwaan_z4_hetero_kv --gpu` **`24/24`** (`qwen35-8L` GPU `23088 t/s` pp, `503.2 t/s` dec, `F32/F16=0.000e+00`), `test_zwaan_z43_moe_qsa --only-qsa` **`92/92`** (`2K..32K` CPU+SM75). Terminated cleanly (`No active sessions found`, **`0.07 CU`** spent, balance `3823.01 CU`).

### Basalt Research Addendum (`RESEARCH_ONLY`, `jesdga95/basalt` @ `709fb5c`, MIT)

Blackwell-only (`sm_120`/`sm_121`, CUDA 13, custom `.basalt` pack, zero `sm_75`). No Basalt backend imported; GGUF retained (Basalt's own table shows Unsloth GGUF `UD-Q4_K_XL` `KLD 0.0675 / 93.30% top-1` beats calibrated NVFP4 `0.0966 / 91.86%`). Transferable concepts routed to: `Z5` (`#29`: decayed-freq LRU + `admit_margin`, `Homes` planner, `recall_`, profile persistence, `host_plan`), `Z6` (`#34`: bounded event waits, host-VMM probe), `Z7` (`#31`/`#45`: speculative drafting caveats), `Z8` (`#37`: calibrated quant / variable-bitrate packing), `Z9` (`#44`: multi-GPU `peer`/`split` + double-buffered `staged_copy`).

## 4.4 Z4.3b Native MoE Correctness Closure (`2026-12-20`)

### 1. `Gemma4-26B-A4B-Q4_0` CPU-vs-CPU Residual — **CLOSED (0 graph bug)**

Probe: `gemma26_probe` (`pp=20, n_ctx=64, F16 KV, Standard attn, 4 threads`) vs pinned `llama.cpp` `1579b02`.

| Config | First Divergent Tensor | `max_abs` | `result_output` | Top-5 Margin (ZW vs RF) | First Divergent Free-Run Token |
| --- | --- | ---: | ---: | ---: | --- |
| `use_extra_bufts=true` (`CPU_REPACK` ON in RF, 368 tensors) | `Qcur_normed-0` (`3.815e-06`) → `attn_post_norm-0` (`1.606e-02`) → `ffn_moe_topk-1` (`2/160` mism) | `3.567e+00` | `cos=0.99414130` | `0.63548` vs `0.35135` | idx `2`: `9340` vs `4925` (ZW `10241 236772 9340 ...`, RF `10241 236772 4925 ...`) |
| `use_extra_bufts=false` (matched plain CPU vs plain CPU) | _none_ (30/30 layers exact) | **`0.000000e+00`** | **`cos=1.00000000`** (`262,144` logits) | **`0.63548` vs `0.63548`** | _none_ (`8/8` exact: `10241 236772 9340 236772 9340 236772 9340 236772`) |

Matched top-5 logits: `[10241]=20.38812 [15106]=19.75265 [236772]=18.34971 [5700]=16.42840 [497]=15.43320`. Harness fixed in `tests/cpp/bench_zwaan_z43.cpp` (`mp.use_extra_bufts = !force_cpu_ops`) and `tests/cpp/test_zwaan_z43_moe_qsa.cpp` (`mp.use_extra_bufts = (n_gpu_layers > 0)`, `offload_kqv/op_offload = (n_gpu_layers > 0)`).

### 2. `NativeMoEStreamer`, `PagedKvCache` & `QSA` Audit Fixes

- `engine/src/zwaan_moe_streamer.cpp` (`988` lines — under 1000-line ceiling; flag for Z5 split):
  - Overflow-safe checked arithmetic (`checked_add_u64`/`checked_mul_u64`/`checked_add_sz`/`checked_align_up_sz`, saturating `estimate_native_memory`).
  - Reset `ext_stats_.vram_pinned_bytes_alloc = 0` in `release_ring_and_pins()` (fixed double-counting on re-plan).
  - Rejected duplicate `layer_idx` and `max_stream_bytes == 0` in `plan_layers()`, with symmetric rollback on mid-loop `host_stage_buf` alloc failure.
  - Respected `cfg_.host_pin_budget_bytes == 0` as zero pinned host staging (previously allocated `2 * max_layer_bytes_`).
  - **Budget fix:** charged per-slot `slot.host_stage_cap` against `host_pin_used_bytes_` (verified on `OLMoE` `host_pin_budget=512 MiB`: `pin_alloc` dropped from **`695.0 MiB`** over-budget to **`417.0 MiB`** within budget).
  - `stage_host_pinned_bytes()` checks budget before alloc, rejects null `t->data` before offset shift, bounds-checks `memcpy`; `prefetch_layer()` propagates non-`Ok`, bounds-checks offsets, and calls `abort_partial_upload()` (`ggml_backend_synchronize`) on mid-layer failure.
- `engine/include_internal/zwaan_paged_kv.h`, `engine/src/zwaan_paged_kv_share.cpp`: single-lock two-phase `can_seal_seq_prefix_locked()` + `can_seal_seq_prefix()` so failed seals never leave partial block seals or a lock-drop TOCTOU window.
- `engine/src/zwaan_qwen2_lifecycle_seq.cpp`: pre-validate `pkv_.can_seal_seq_prefix()` before `recr_.seal_prefix_checkpoint()` (prevents orphan recurrent checkpoint); restored `ExecStatus::Unsupported` on `NoCheckpoint`; mark `qsa_dirty_ = true` on `seq_fork_prefix()` (and `abort_active_plan()` in `zwaan_qwen2_eval.cpp`).
- `engine/src/zwaan_qwen2_layer_major.cpp`: propagate `MoEStreamStatus::Cancelled` from `next_moe` `prefetch_layer()`.
- `engine/src/zwaan_qwen2_runner.cpp`: **P0 fix** — sized `qsa_kpool_slab` rows to `max(cfg.n_ctx, kv_tier_row_capacity())` when `qsa_active_` (previously `GGML_ASSERT(i1 < ne1)` in `ggml_compute_forward_set_rows` when `PagedKV` physical slot count exceeded `n_ctx`); guarded `top_k >= kpool`; checked `strm->init(...)` in `CpuExperts` branch.

### 3. `Qwen3.5-0.8B-Q4_0` Real-Model Verification (`z4_arch_verify`, `n_ctx=512, n_gen=16`)

Official `ggml-org/Qwen3.5-0.8B-Q4_0.gguf` (`537 MB`, 24L: 18 DeltaNet + 6 Gated Attn + `IMRoPE [11,11,10,0]`):

| Backend / Attn | Load (ms) | TTFT (ms) | Prefill (`t/s`) | Decode (`t/s`) | VRAM Δ (MiB) | KV (MiB) | `max_abs` vs `1579b02` | Greedy | Paged vs Contig |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU / STD (`--no-repack`) | 42.16 | 97.03 | 51.53 | 15.26 | 0 | 6.0 | **`0.000000e+00`** | `16/16` (`11751`) | `0.000000e+00` |
| SM86 / FA | — | — | 96.47 | 20.28 | 586 | 6.0 | **`0.000000e+00`** | `16/16` (`11751`) | `0.000000e+00` |
| SM86 / STD | — | — | 95.28 | 20.65 | 586 | 6.0 | **`0.000000e+00`** | `16/16` (`11751`) | `2.454e-01` (cross-shape `bs16/256`) |

`Qwen3-Next`: no small official GGUF (<10 GB) exists on Hugging Face (only `80B-A3B` checkpoints); remains `VERIFIED_SYNTHETIC`.

### 4. Qwen4 Long-Context QSA Status (Execution vs Allocation vs Retrieval)

- **Synthetic + `1579b02` CPU oracle (matched `use_extra_bufts=false`):** `n_ctx=16, pp=12 (qsa=0)` `max_abs=2.831e-07`, `argmax 58==58`; `n_ctx=17, pp=15 (qsa=1)` `max_abs=1.788e-07`, `argmax 5==5`; `n_ctx=64, pp=48 (qsa=1)` `max_abs=2.980e-07`, `argmax 28==28`. Prefix attach + COW + `kv_migrate_seq` + continuation logit parity (`<1e-5`) PASS; `2K..32K` scale sweep (`prompt=300 > top_k=16`) CPU+SM86 `10/10` PASS.
- **Real `Qwen4-35B-A3B-Q4_K_M` (`n_ctx=4096, pp=2080 > indexer.top_k=2048` needle `"739154"`):** **Hardware-limited (`NOT_COMPLETED`)** on 31 GiB RAM box. Cold `31.6 GB` mmap exceeded `~24 GiB` available page cache and thrashed SSD (`D<sl+` state, `9.25 GB` read in `4m59s`, chunk 0/9 incomplete); killed cleanly. Real `pp=64` execution parity (`8/8` greedy vs `ORACLE-CPU-PURE`) and `2K..32K` allocation remain verified, while real `pp > 2048` needle retrieval requires a `>=48 GB` RAM host (or faster high-RAM VM).

### 5. Performance Bottleneck Attribution (`olmoe_attrib`, `OLMoE-1B-7B-Q2_K`, `pp=128, gen=16`)

| Mode | Prefill (`t/s` / `ms`) | Decode (`t/s` / `ms`) | Avg Decode Comp (`ms`) | Splits (`pp` / `dec`) | Syncs (`pp`) | Streamer Telemetry |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `RESIDENT (offload_exp=1)` | **622.86** / 205.5 | **193.37** / 77.6 | 5.10 | `1` / `1` | `1` | `0 MiB` (beats `ORACLE-ARGUS-HYBRID` `190.82 t/s`) |
| `CpuExperts (offload_exp=0)` | 168.55 / 759.4 | 58.91 / 254.6 | 16.88 | `48` / `33` | `1` | `0 MiB` (prior `20.42 t/s` was ~8× `RoutingCollector` `node_observer` artifact) |
| `Mixed (offload_exp=0, ring=512M)` | 136.67 / 936.6 | 34.98 / 428.8 | 28.39 | `0` / `33` | `16` | `h2d=2224 MiB`, `xfer=867.0 ms` (**92.6%**), `wait=0.05 ms`, `bw=2.69 GB/s`, `hits=0 misses=16`, **`pin_alloc=417.0 MiB`** |
| `PURE-CPU (ngl=0)` | 166.53 / 768.6 | 41.64 / 360.2 | 23.88 | `1` / `1` | `1` | `0 MiB` |

- **Why `OLMoE` native `Mixed` trails resident reference:** PCIe H2D streaming of `2224 MiB` across Gen3 x4 (`2.69 GB/s`) takes `867.0 ms` (**92.6%** of prefill), and decode falls back to `CpuExperts` with `33` CUDA↔CPU graph splits vs `1` resident split.
- **Why `Qwen4` native `Mixed` (`9.63`/`4.33 t/s`) trails prior `v2.4.0` ref (`20.4–20.8 t/s`) & `ORACLE-CPU-PURE` (`24.83`/`7.54 t/s`):** (1) `offload_routed_experts=false` streams all `17,280 MiB`/chunk across PCIe (`~5.8 s` floor) plus CPU `std::memcpy` into pinned staging (`upload_one`); (2) `eval_ubatch_layer_major` rebuilds/resets/allocs/syncs a separate `ggml_cgraph` 40× per chunk and round-trips pageable `h_cur` D2H+H2D each layer alongside unchanged metadata/QSA inputs; (3) decode (`n_tokens=1`) falls back to `CpuExperts` with `80+` splits and no `argus_moe_split_opt`/`argus_hetero_overlap`/`CPU_REPACK`/hot-expert cache. Deferred to Z5 (`#29`) / Z6 (`#34`).

### 6. Z4.3b Regression & Sanitizer Evidence (Post-Fix)

- `test_zwaan_z43_moe_qsa --only-olmoe --oracle` (SM86): **`42 PASS, 0 FAIL`** (native + `1579b02` CPU oracle `argmax 187==187`).
- `test_zwaan_z43_moe_qsa --only-qsa --oracle` (CPU+SM86): **`119 PASS, 0 FAIL`** (`max_abs <= 2.980e-07` vs `1579b02` CPU oracle; `2K..32K` CPU+SM86 native parity).
- `compute-sanitizer --tool memcheck` `--only-olmoe` (SM86): **`41 PASS, 0 FAIL, 0 errors`**; `--only-qsa` (CPU+SM86, pre-lock-rename): **`119/119, 0 errors`**.
- `test_zwaan_z2_integration` (CPU+SM86): **`1043 passed, 0 failed`** (`0.000e+00` all 10 cells).
- `test_zwaan_z4_hybrid` (CPU): **`314 PASS, 0 FAIL`** (`0.000e+00` all 5 variants + prefix sweep).
- Pre-final 2-line `host_pin_used_bytes_` suites (unchanged codepaths): `test_zwaan_c99_abi` PASS, `test_zwaan_z4_architectures` CPU `143/143` + SM86 `264/264`, `test_zwaan_z4_hetero_kv --gpu` `50/50` (`gemma-4-E4B`), `test_zwaan_native_z1` `332/332`, Rust `daemon_integration` `3/3` (outside sandbox), Python `44/44`.
- **SM75 Tesla T4 (`z43b-t4`, exact commit `3702051`, `Tesla T4, 7.5, 15360 MiB, driver 580.82.07`):** reused `#57` `0.1.0a5` GGML/CUDA substrate (`14.0 s`, zero `libzwaan_*`/`libllama`, zero CUDA recompile), built candidate engine in `66.42 s`, `validation_s=232.37 s`, `total_s=312.88 s`, `exports=47`, `zero_libllama=True`. Gates (**native parity only — no `libllama` oracle on T4**): `test_zwaan_c99_abi` **PASS**, `test_zwaan_z4_architectures` **`264/264`**, `test_zwaan_z4_hybrid` **`314/314`** (`prefix_sweep worst_max_abs=0.000e+00`, matched `0.000e+00`), `test_zwaan_z4_hetero_kv --gpu` **`24/24`** (`qwen35-8L` GPU `F32/F16=0.000e+00`, `prefill_128=5.52 ms` `23,174 tok/s`, `decode=493.3 tok/s`, `mig_D2H=3342.2 us`, `mig_H2D=3561.3 us`), `test_zwaan_z43_moe_qsa --only-qsa` **`113/113`** (`2K..32K` CPU+SM75 + prefix/COW/migrate/seal). Terminated cleanly (`No active sessions found`, `Active assignments: 0`, **`0.11 CU`** spent: `3822.90 -> 3822.79`).

## 5. GitHub Roadmap Mapping (Reusable Architectural Dependencies)

- **#26** — Umbrella: Native MoE & multi-architecture graphs (Z4.1/Z4.1b/Z4.2/Z4.3 active)
- **#27** — Z4.2: Hybrid & recurrent state (`DeltaNet`, `SSM`, `ShortConv`, `RWKV`) + reuse boundaries (real `Qwen4-35B` executed in Z4.3!)
- **#28** — Z4.3: Native P3 layer-major MoE streaming & long-context QSA (implemented & verified CPU/SM86/SM75 @ `851f4ad`)
- **#29** — Z5: Adaptive execution planner, DDR probing & Basalt `Homes`/decayed-LRU/profile/`recall_` ideas
- **#34** — Z6: Dynamic-shape CUDA Graphs, bounded waits & host-VMM probe
- **#35 / #36** — Upstream GGML CUDA kernel caveats (`fattn-mma-f16` FP16 accum, MMQ `initcheck`)
- **#37** — Z8: Ternary/BitNet, calibrated/variable-bitrate packing & `Q4_0` KV quality
- **#44** — Z9: Speculative decoding, multi-GPU `peer`/`split` & `staged_copy` research
- **#51** — MLA compressed latent KV & decoupled RoPE
- **#52** — Heterogeneous per-layer KV in `PagedKvCache` & shared-KV token pruning
- **#53** — Specialized attention/activation/RoPE primitives (MXFP4, sinks, SwiGLU-OAI, LongRoPE, relative bias/SiTU, sparse indexer, parallel residual)
- **#54** — Multi-family tokenizer & chat-template parity (SPM, `gemma4`, `llama-bpe`, `olmo`, etc.)
- **#55** — Looped/hyper-connection graph primitives & unverified checkpoint tracking (`Qwen 3.8`, `Flash Next`, `Inkling2-Loop`)

## 6. Z5 Adaptive Execution & Performance Closure Addendum (`2026-12-22`)

Full post-reboot baselines, matched `llama.cpp 1579b02` comparison, `nsys` decomposition, adaptive planner calibration, E1–E4 experiment ledger, and Z6 sequence live in [`docs/measurements/z5-baseline-post-reboot/REPORT.md`](../measurements/z5-baseline-post-reboot/REPORT.md) and [`docs/research/z5-competitive-architecture-study.md`](../research/z5-competitive-architecture-study.md) (`sprint/z5-adaptive-execution`, base `v0.1.0-beta.3` @ `6033b69`; contaminated pre-reboot capture quarantined separately).

- **Correctness/default closures:** `#68` (`11dc50b`, native absent default coerced to `f16`; explicit opt-in preserved), `#48` A1 CUDA cache isolation (`53e86fc`), A4 split release-tag ruleset policy (`b144b22`), `#35`/`#36` reproduced as inherited GGML defects on SM86 CUDA 13.5 (no permanent substrate patch).
- **Verified Z5 optimization deltas (clean post-reboot SM86, 3-round A/B medians):**
  - **E1 (`ZWAAN_RECR_D2D_BACKUP`, default ON, ACCEPTED):** `Qwen3.5-0.8B` GPU `20.82 → 168.56 tok/s` (**`8.10×`**) decode and `1,161.6 → 4,691.4 tok/s` (**`4.04×`**) prefill, `32/32` bit-exact, `memcheck` `0 errors`, `test_zwaan_z4_hybrid --gpu` `626/626`.
  - **E2 (`ZWAAN_SCHED_OP_OFFLOAD=0`, env gate, CONDITIONAL):** `Gemma-4-26B pp=64` prefill `15.5 → 40.0 tok/s`, `-5.0 GiB` RSS, `-206 MiB` VRAM, `32/32` bit-exact; crossover near `pp ≈ 175` tokens (`pp=256` favors `oo=1`: `60.9` vs `41.7`).
  - **E4 (`ZWAAN_CPU_REPACK=1`, opt-in `Q4_0`/`Q4_K` with RAM headroom guard, CONDITIONAL; `Q2_K` REJECTED & disabled):** `Gemma-4-26B Q4_0` `pp=64`: `38.4/20.27 → 59.0/22.16 tok/s`, `pp=256` (post-reboot ABBA, `e4_post_reboot_pp256.jsonl`): `oo=0` `47.30/20.32 → 67.40/22.59 tok/s` (`load 15.1 s`, RSS `24.4–24.5 GiB` / HWM `26.3 GiB`, `exp_gpu_mib=0`), `oo=1` `61.14/20.74 → 66.24/22.08 tok/s` (`-206 MiB` VRAM). Pure-CPU matches `llama.cpp 1579b02` CPU `0.000e+00`, and `oo0_rp1 == oo1_rp1` `0.000e+00` (8/8 steps), while hybrid-to-CPU oracle divergence on non-repacked (`oo0_rp0` `cos=0.7332`, `oo1_rp0` `cos=0.7034`) and repacked (`oo0_rp1` `cos=0.6980`) paths retains `MOE_ROUTER_CASCADE` as the current evidence-supported hypothesis (NOT proof of zero defect); both divergence and `CPU_REPACK` duplicate residency/memory accounting are tracked in **Z5.2**.
- **Physical bandwidth ceiling note:** On `i5-11300H` (`36.7 GB/s` DDR peak, `3.13 GB/s` PCIe Gen3 x4, `19–20 GiB` free host RAM), `Qwen4-35B-A3B` (`29,305 MiB` cpu mmap) is `StorageIoBound` (`0.53 tok/s` cold `t0`, `majflt=4.12M`) — `40 tok/s` requires `48–64 GiB` RAM + avoiding SSD paging.
- **Unverified / `NOT_TESTED` in Z5:** Windows SM75/80/89, macOS Metal, Colab T4 (`SM75`), L4/A100/Blackwell, ROCm, ARM64, FerrousLLM (Windows-only).
