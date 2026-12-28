# Z10-Final Adaptive Speculative Execution Inventory & RFC

> Status: **DESIGN RFC (Phase A — research & design only, no C++ edits)**  
> Base commit: `107aad8482317eaddf8c14853ac3aa68a6bd69d6` (`sprint/z10f-arch-dense`)  
> Upstream reference: unmodified `llama.cpp` `1579b02` (`scratch/llama.cpp-v240/`)  
> Epistemic tags: `[VERIFIED]` (read directly in repo / `llama.cpp 1579b02`), `[WEB_REPORTED]` (external public docs, not locally downloaded/run), `[DESIGN]` (proposed architecture), `[UNVERIFIED]` (requires future hardware/checkpoint test).

---

## 1. Existing Zwaan Code Inventory `[VERIFIED]`

| Component | Path (LOC) | Current Behavior & Gaps |
|---|---|---|
| Public Spec C99 ABI v1 | `include/zwaan_spec.h` (`215L`) | Frozen `ZWAAN_SPEC_ABI_VERSION = 1u`; declares `14` `zwaan_spec_*` symbols (11 sidecar + 3 n-gram) inside `libzwaan_native_ext.so` (`51` total exported symbols; core `include/zwaan_engine.h` stays `47/47`). `zwaan_spec_arch_t` only knows `EAGLE3 (1)` and `GEMMA4_ASSISTANT (2)`. No controller, capability query, MTP, or DFlash2 types. |
| Ext ABI glue | `engine/src/zwaan_ext_abi_spec.cpp` (`452L`) | Exception firewall + `check_pod` / `check_pod_out` validation. `zwaan_spec_draft_from_target` (`:240-315`) copies captured hidden layers through host `std::vector<float>` (`l` in `0..2` for EAGLE-3, `-1` for Gemma-4 Assistant). `zwaan_spec_rollback` (`:317-353`) calls `kv_rollback_seq` only (no recurrent snapshot path). |
| N-gram drafter | `engine/src/zwaan_spec_ngram.{h,cpp}` (`43L` / `375L`) | Default-OFF (`enabled=false`), `n_gram_min=2`, `n_gram_max=4`, `max_draft_tokens=4` (range `1..32`), `max_lookup_window=4096`. Uses static `k`; zero adaptive controller. On `has_recurrent_state()`, uses `save_recurrent_snapshot` + `rollback_seq_with_recurrent_snapshot` + replay (`[next_tok, draft[0..n_acc-1]]`), and fails closed via `has_shared_qsa_partial_tail` (`:183-186`). `StatsGuard` always flushes `*out_stats`. |
| Draft sidecar runner | `engine/src/zwaan_spec_runner.{h,cpp}` (`205L` / `624L`) | Pure `libggml` CPU-only backend (`GGML_BACKEND_DEVICE_TYPE_CPU`, `:366-367`). Reads `eagle3` & `gemma4-assistant`. Uses flat `std::vector<std::vector<float>>` per-seq KV (`:500-501`). Checks raw `wbytes + kv_total <= max_draft_vram_bytes` (`:359-364`) instead of `ZwaanResourceBudget`. Allocates/frees temporary `ggml_backend_buffer_t` inside `compute_and_extract` on every call (`:117-150`) instead of `ZwaanBufferPool`. |
| Draft step graphs | `engine/src/zwaan_spec_steps.cpp` (`307L`) | Two-stage CPU split graph for `run_eagle3_step` (`:12-155`, supports `d2t` scatter to `-INFINITY`) and per-layer loop for `run_gemma4_step` (`:157-305`, SWA mask + `attn_q_norm` + `nextn_proj_pre`/`post` + `layer_output_scale`). Zero batch tree verify or DFlash2 conv/selector support. |
| Target hidden capture | `engine/include_internal/zwaan_qwen2_runner.h` (`:400-403`), `engine/src/zwaan_qwen2_graph.cpp` (`:898-920`) | Opt-in `hidden_capture_layers_` only matches `"result_norm"` (`-1`) and `"l_out-<il>"` (`:905-911`). **Gap:** does not capture un-collapsed `qwen4exp` HC residual `[n_embd*hc, n_tokens]`, `qwen4exp` post-FFN residual, or pre-final-norm residual needed by DeepSeek/GLM/Qwen3.5/MiMo2 MTP blocks. |
| Runner rollback APIs | `engine/include_internal/zwaan_qwen2_runner.h` (`:369-377`), `engine/src/zwaan_qwen2_lifecycle_seq.cpp` | Exposes `save_recurrent_snapshot`, `rollback_seq_with_recurrent_snapshot`, and `has_shared_qsa_partial_tail`. Host-bounce snapshot works for `n_seq_max=1` and `paged_kv={false,true}` (CPU verified); D2D GPU shadow snapshot not yet implemented. |
| NextN/MTP trunk guard | `engine/include_internal/zwaan_gguf_loader.h` (`:116`), `engine/src/zwaan_gguf_kv.cpp` (`:217`), `engine/src/zwaan_arch_desc.cpp` (`:447,654,703,750`), `engine/src/zwaan_arch_catalog_moe.cpp` (`:222-226`) | Parses `<arch>.nextn_predict_layers`, rejects `< 0` or `>= block_count`, sets `n_layers = block_count - nextn_predict_layers` so MTP blocks (`blk.40` on Unsloth `Qwen4-35B-A3B UD-Q4_K_M`) are **never** executed as trunk layers. Note: `zwaan_arch_desc.cpp:782` (Gemma4) and standalone hybrid loaders (`kimi`/`lfm3`/`lightning`/`inkling`) still need follow-up audit (assigned separately to Track A2). |
| Memory admission & pools | `engine/include_internal/zwaan_admission.h` (`:813-860`), `zwaan_buffer_pool.h` (`:23-88`), `zwaan_residency.h` (`:24-64`) | `ZwaanResourceBudget` (11-bucket UMA/discrete validator, notes `"gpu_weights_bytes // Offloaded GPU weights (+ mmproj/MTP GPU weights)"`), `ZwaanBufferPool` (`TempExecGpu`/`TempExecHost`/`PinnedHostStaging`/`ContextMutable*` with event sync), and `ResidencyController` (`FileBackedLazy`/`FileBackedStreaming`/`AnonRepacked`/`MutableRuntime`/`DeviceOffloaded`). None are wired into `SpecDraftRunner`. |
| Expert cache | `engine/include_internal/zwaan_expert_cache.h` | Currently uniform at `107aad8`; Track 1 (`89e1b613`, pending verifier) upgrades to grouped heterogeneous pools with `release_arena_with_reason` and per-group byte budgets. Any MTP block carrying MoE experts must share or budget against those pools instead of bypassing them. |

**Existing discrepancy caught `[VERIFIED]`:** `zwaan_spec_runner.cpp:299` looks up `eagle3.extract_layers`, whereas `llama.cpp 1579b02` (`src/llama-arch.cpp:452`, `src/models/eagle3.cpp:6`) defines `LLM_KV_TARGET_LAYERS = "%s.target_layers"`. Loader must accept `target_layers` first and fall back to `extract_layers` for legacy fixtures (emitting explicit metadata source in diagnostics).

---

## 2. Speculative Method Specification Matrix

### 2.1 Overview

| Method | Kind | Draft Weights / Sidecar | Target Tap Point | Attention / Positional | Vocab Mapping |
|---|---|---|---|---|---|
| Prompt-Lookup N-gram | Non-parametric | None (`0 B`) | None (token history only) | N/A | Exact target token IDs |
| Native MTP / NextN | Embedded `blk.{n_layer..n_layer_all-1}` | Inside target GGUF (`nextn_predict_layers`) | Final trunk hidden `h` (model-specific, see §2.2) | Same as trunk layer; separate draft KV/position `pos` | `shared_head_head` or `model.output` |
| EAGLE-3 | External 1-layer sidecar (`eagle3`) | Separate GGUF (`block_count == 1`) | 3 trunk layers `[low, mid, high]` (`target_layers`) | Causal NeoX RoPE; `wq/wk/wv` take `2*n_embd` `[norm(e); norm(g)]` | Optional `d2t` `I64[n_draft_vocab]` -> `-inf` scatter |
| Gemma 4 Assistant | External sidecar (`gemma4-assistant`) | Separate GGUF (`embedding_length_out != embedding_length`) | Final `result_norm` (`n_embd_target`) | Causal NeoX RoPE + interleaved SWA, `Q`-only RMSNorm (`K==Q` view if no `wk/wv`) | Own tied `token_embd`/`output` |
| DFlash2 | External parallel block-diffusion sidecar (`dflash`) | Separate GGUF (`selector_hidden.weight` present) | Multi-layer `target_layers` fused via `fc` + `enc_output_norm` (or per-layer `ctx_mix`) | Non-causal block attention over `block_size`, M-RoPE/NeoX sections, two-tap dynamic conv | Optional `d2t`; pairwise selector over top-`k` per slot |

### 2.2 Native MTP / NextN Families (CRITICAL: NEVER execute as trunk) `[VERIFIED in llama.cpp 1579b02]`

All MTP families share `<arch>.nextn_predict_layers` and `n_layer = block_count - nextn_predict_layers`, executing `il = n_layer + nextn_layer_offset` strictly in a dedicated `DECODER_MTP` graph:

- **Input fusion (common):** `concat(rms_norm(tok_embd, blk.{il}.nextn.enorm.weight), rms_norm(h, blk.{il}.nextn.hnorm.weight), dim=0) -> mul_mat(blk.{il}.nextn.eh_proj.weight [2*n_embd, n_embd])`.
- **DeepSeek-V3/R1/V3.1/V3.2** (`deepseek2.cpp:159-164, 187-405`; `deepseek32.cpp:137-142`):
  - Tensors: `nextn.{eh_proj,enorm,hnorm}.weight` (req), `nextn.{embed_tokens,shared_head_head,shared_head_norm}.weight` (opt; fallback to trunk `tok_embd`, `output`, `output_norm`).
  - Tap point: un-normalized final trunk hidden `h` (`[n_embd]`). Draft output `t_h_nextn` feeds chained MTP steps (`offset = 0..n_layer_nextn-1`).
- **GLM-4 / GLM-4.5 MoE / GLM-5 Next** (`glm4.cpp:52-59`, `glm4-moe.cpp:107-272`, `glm5-next.cpp:176-655`):
  - Same `nextn.*` tensor layout as DeepSeek. `shared_head_norm` falls back to `output_norm`, `shared_head_head` falls back to `output`.
- **Qwen3.5 / Qwen3.5-MoE / Qwen3-Next** (`qwen35.cpp:124-666`, `qwen35moe.cpp:137-727`, `qwen3next.cpp:115-667`):
  - Same `nextn.*` tensor layout as DeepSeek; full-attention MTP layer (`is_recurrent=false`) even when trunk is DeltaNet-hybrid. Note: draft memory has zero recurrent layers.
- **Qwen4Exp** (`qwen4exp.cpp:333-339, 673-750`, `llama-arch.cpp:805-807`):
  - **Different HC layout!** `nextn.enorm.weight [n_embd]` (broadcast across `hc`), `nextn.hnorm.weight [n_embd, hc]`, `nextn.eh_proj.weight [2*n_embd, n_embd] -> [n_embd, hc, n_tokens]`.
  - Tap point: **un-collapsed post-FFN Hyper-Connection residual** `res_hc` (`[n_embd*hc, n_tokens]`), NOT `result_norm`!
  - Head tensors: `nextn.hc_head_norm.weight [n_embd, hc]`, `nextn.hc_head_down.weight [hc_dim, hc_lr]`, `nextn.hc_head_up.weight [hc_lr, hc_dim]` -> `build_hc_mix` -> `model.output` (no `shared_head_head`/`shared_head_norm`).
  - Attention: full-attention QSA layer (`indexer.*` optional; `qwen4exp.cpp:705-709`), zero recurrent state (`s_copy` unused placeholder).
  - **Implication for Zwaan:** requires adding an optional HC-residual tap ID (e.g., `-2` for `res_hc_final`) in `zwaan_qwen2_graph.cpp` before Qwen4 MTP can run.
- **MiMo-V2 (`mimo2.cpp:28-76, 252-369`) & MiMo-7B (`[WEB_REPORTED]`)**:
  - `mimo2`: same `nextn.{eh_proj,enorm,hnorm,embed_tokens,shared_head_head,shared_head_norm}` plus optional `blk.{il}.layer_out_norm.weight [n_embd]`, sliding-window attention flags, and `n_layer_nextn` chaining (`offset = 0..n_layer_nextn-1`).
  - `bailingmoe2`/`bailingmoe3` (`bailingmoe2.cpp:75-80`, `bailingmoe3.cpp:149-152, 418-503`) and `cohere2moe` (`cohere2moe.cpp:124-129, 288-404`): identical `nextn.*` contract (`bailingmoe3` uses `layer_out_norm` as `shared_head_norm`).
- **Positional invariant:** MTP block predicting token `t+1` from `(tok_t, h_{t-1})` uses target position `pos(tok_t)` and writes into **MTP-owned KV slots** (never mutating trunk KV or recurrent state).

### 2.3 DFlash2 Spec (`dflash.cpp` + `dflash2.cpp` `[VERIFIED in llama.cpp 1579b02]`)

- **Architecture ID:** `general.architecture = "dflash"`; variant detected by presence of `selector_hidden.weight` (`dflash.cpp:40, 48-50`, vs `markov_w1.weight` for DSpark and `lilicorr.hidden_size` for LiliCorr).
- **GGUF metadata keys (`llama-arch.cpp:452, 457-463`, `dflash.cpp:9-87`):**
  - Required for DFlash2: `dflash.target_layers` (int array), `dflash.block_size`, `dflash.conv_kernel_size`, `dflash.conv_group_size`, `dflash.selector_rank`, `dflash.selector_top_k`.
  - Optional: `dflash.selector_softcap_after_correction` (bool), `dflash.hidden_act` (`silu`/`gelu`/`swigluoai`), `dflash.rope.dimension_sections`, `dflash.attention.sliding_window{,_pattern}`, `dflash.attention.rope_pattern`, `dflash.final_logit_softcapping`, `dflash.hyper_connection.count` (DSV4 backbone), `dflash.attention.kv_lora_rank` (Mistral-Large-4 backbone).
  - Precondition checks (`dflash2.cpp:9-15, 35-37`): `n_embd % conv_group_size == 0`, `n_embd >= top_k * (top_k + 1)`.
- **Tensor names & shapes (`dflash.cpp:97-170`, `dflash2.cpp:17-50`):**
  - Shared/optional: `token_embd.weight [n_embd, n_vocab]` (opt), `token_embd_norm.weight [n_embd]` (opt), `d2t [n_vocab_draft]` (opt), `fc.weight [n_embd_inp, n_embd]` (req unless `blk.0.ctx_mix.weight`), `enc_output_norm.weight [n_embd]`, `output_norm.weight [n_embd]`, `output.weight [n_embd, n_vocab_draft]` (opt; shares target `output` if absent).
  - Two-tap dynamic depthwise conv (per layer `i`, `groups = n_embd / conv_group_size`, `projected = 2 * kernel * groups`):
    - `blk.{i}.attn_conv_base [n_embd, kernel, 2]`, `blk.{i}.attn_conv_proj.weight [n_embd, projected]`
    - `blk.{i}.ffn_conv_base [n_embd, kernel, 2]`, `blk.{i}.ffn_conv_proj.weight [n_embd, projected]`
    - Semantics (`dflash2.cpp:53-116`): side `0` wraps sublayer input (`noise_norm` / `ffn_norm`), side `1` wraps sublayer output (`attn` / `ffn`). Left-pads `tap > 0` strictly **within each block** (`block_size`) so taps never cross block boundaries. Dynamic coeff `coeff_all` adds to learned `base_side`, elementwise multiplies shifted `blocks`, sums across `min(kernel, block_size)` taps.
  - Pairwise path selector (`dflash2.cpp:17-19, 120-213`):
    - `selector_predecessor.weight [rank, n_vocab]`, `selector_successor.weight [rank, n_vocab]`, `selector_hidden.weight [n_embd, rank]`.
    - Computes `top_k` candidates + unary logits per slot; builds `gate = selector_hidden @ res->t_embd`. For slot `1` (predecessor = anchor token, `n_pred=1`) and slots `2..block_size-1` (predecessor = `top_k` candidates at `pos-1`), computes bilinear score `(prev * gate) @ next + unary` (plus optional post-correction softcap), packs `[cand_ids (top_k), scores (top_k^2)]` into `res->t_h_nextn` (`[n_embd, block_size * n_blocks]`) for CPU DP/greedy path walk.
- **License & checkpoint availability `[WEB_REPORTED]`:**
  - `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF` (Apache-2.0, ~603M params): BF16 ~1.22 GB, Q8_0 ~652 MB, Q6_K ~506 MB, Q5_K_M ~432 MB, Q4_K_M ~362 MB. Also `incoai/Qwen3.8-27B-DFlash2` (Apache-2.0). Target checkpoint compatibility (`Qwen3.8-*`) is separate from `Qwen4-35B-A3B` — **no verified Qwen4-35B-A3B DFlash2 checkpoint exists yet** `[UNVERIFIED]`.

---

## 3. Proposed Architecture `[DESIGN]`

```mermaid
flowchart TD
    Meta["Target GGUF + Optional Draft GGUF"] --> Reg["SpecCapabilityRegistry"]
    HW["Hardware Probe + ZwaanResourceBudget + ExpertCache"] --> Adm["SpecAdmissionGate"]
    Reg --> Adm
    Adm --> Ctrl["AdaptiveSpecController (default OFF / opt-in adaptive-auto)"]
    Ctrl --> D1["NgramDrafter"]
    Ctrl --> D2["NativeMtpDrafter (NextN)"]
    Ctrl --> D3["Eagle3Drafter"]
    Ctrl --> D4["Gemma4AssistantDrafter"]
    Ctrl --> D5["DFlash2Drafter"]
    D1 & D2 & D3 & D4 & D5 --> Tx["VerifyTransaction (kv_rollback / recurrent snapshot / COW)"]
    Tx --> Target["Qwen2Runner (batched verify)"]
    Target --> Metrics["StepCostTelemetry (draft+verify+rb+xfer+sched)"]
    Metrics --> Ctrl
```

### 3.1 Core Interfaces (`engine/include_internal/zwaan_spec_framework.h`)

- `enum class SpecMethodId : uint8_t { None, Ngram, NativeMtp, Eagle3, Gemma4Assistant, DFlash2 }`.
- `struct SpecCapabilities`: `method`, `requires_hidden_capture`, `tap_layer_ids[]`, `tap_kind` (`ResultNorm | LayerOut | PreNormFinal | HyperConnResidual`), `supports_recurrent_target`, `requires_own_kv`, `parallel_block_size`, `has_d2t`, `has_pairwise_selector`, `estimated_weight_bytes`, `estimated_kv_bytes`, `estimated_scratch_bytes`, `device_affinity` (`Cpu | Gpu | MatchTarget`).
- `class ISpecDrafter`:
  - `capabilities() const -> const SpecCapabilities &`
  - `admit(const ZwaanResourceBudget &, const ZwaanHostMemorySnapshot &, size_t free_vram) -> SpecAdmissionResult`
  - `on_target_commit(seq_id, accepted_tokens, pos_start, hidden_view) -> SpecStatus`
  - `propose(seq_id, history, next_tok, cur_pos, max_k, out_draft) -> SpecStatus`
  - `rollback(seq_id, n_past) -> SpecStatus`
  - `reset_seq(seq_id) -> void`
  - `last_draft_us() const -> uint64_t`
- `class SpecCapabilityRegistry`: inspects target `ModelArchDesc` + `NativeGgufModel` (auto-detects `nextn_predict_layers > 0`, `qwen4exp` HC MTP vs DeepSeek/GLM/Qwen3.5/MiMo2 `shared_head`) and optional companion GGUF (`eagle3`, `gemma4-assistant`, `dflash` + `selector_hidden.weight`). Never activates silently when `mode == Off`.

### 3.2 Metadata Auto-Detection & Hardware/Memory Admission

- Reuse `ZwaanResourceBudget` (`zwaan_admission.h:813`) — add NO second budget struct! Route draft weight bytes into `gpu_weights_bytes` or `resident_model_weights_bytes` / `file_backed_tensor_bytes`, draft KV into `kv_cache_bytes`, scratch into `compute_workspace_bytes` (backed by `ZwaanBufferPool` `TempExecGpu`/`TempExecHost` instead of per-step alloc/free in `compute_and_extract`).
- Coordinate with heterogeneous `ExpertCache`: draft allocation happens **only** after target trunk + KV + minimum OS/VRAM reserve are budgeted; when VRAM is tight (e.g., 4 GB RTX 3050 Ti or 16 GB T4 with 35B MoE), draft either runs on CPU (`resident_model_weights_bytes` / `AnonRepacked`), yields to `Ngram` (`0 B`), or rejects admission (`ZWAAN_STATUS_ADMISSION_REJECTED`) rather than evicting needed GPU layers or causing swap.
- For embedded MoE MTP blocks (e.g., `Qwen4-35B-A3B` `blk.40`), keep MTP tensors in lazy `FileBackedStreaming` / host CPU or a dedicated capped `ExpertGroupKey` pool so `blk.40` never steals VRAM slots from trunk layers `0..39`.

### 3.3 Safe KV & Recurrent Transaction Contract

- **Pure-KV targets:** verify `[next_tok, draft[0..k-1]]` via `zwaan_eval_batch`, accept longest prefix `n_acc`, call `zwaan_kv_rollback(seq_id, cur_pos + 1 + n_acc, -1)` if `n_acc < k` (or stop-trim).
- **Hybrid / recurrent targets (`DeltaNet`, `Mamba`, `QSA`):**
  1. Reuse `save_recurrent_snapshot` + `rollback_seq_with_recurrent_snapshot` + replay `[next_tok, draft[0..n_acc-1]]`.
  2. Once Track A2 lands QSA COW `qsa_kpool` copying, `has_shared_qsa_partial_tail` relaxes strictly for COW-safe contexts and stays fail-closed for corrupt/uncopied tails.
  3. **Optimization path (Phase C):** keep one pinned/D2D shadow recurrent buffer per active sequence when `ResourceBudget` permits, removing host-bounce overhead on `k > 0` verify steps.
- **Draft KV sync invariant:** commit/rollback draft KV **only after** target rollback succeeds (matching `zwaan_spec_rollback` ordering at `zwaan_ext_abi_spec.cpp:329-339`). Never leak draft slots on `Cancelled` / `InternalError`.
- **Single-token / batch verify ceiling:** clamp `max_k` dynamically by `min(user_cap, n_ubatch - 1, remaining_ctx, remaining_max_new_tokens, drafter_max_k)`.

### 3.4 `AdaptiveSpecController` (Default-OFF, Opt-In `adaptive-auto`)

- **Modes:** `Off` (default — zero hook, zero hidden capture, zero snapshot overhead), `Force(method)` (explicit user selection), `AdaptiveAuto` (opt-in capability-driven selection), `Disabled(method)` (per-method deny mask).
- **Objective — committed output tokens/s (NOT raw acceptance rate!):**
  $$\hat{R}(m, k) = \frac{1 + \mathbb{E}[n_{\text{acc}}(m, k)]}{T_{\text{draft}}(m, k) + T_{\text{verify}}(k + 1) + p_{\text{rb}}(m, k)\,T_{\text{rb}} + T_{\text{xfer}}(m, k) + T_{\text{sched}}}$$
  where $T_{\text{rb}}$ includes snapshot + restore + replay on recurrent targets (automatically penalizing high `k` when host-bounce snapshot is expensive or when `ExpertCache` miss rate spikes on `k+1` batched MoE verify!).
- **Control policy:**
  - EMA per `(method, k)` bucket (alpha `0.2`, warmup `8` verify steps per bucket).
  - **Hysteresis:** switch method or `k` only if challenger beats incumbent by `>= 5%` (`1.05x`) over `>= 2` consecutive `16`-token windows (prevents oscillation).
  - **Bounded exploration:** probe adjacent `k ± 1` at most once per `64` committed tokens when variance is non-zero; never probe methods rejected by admission.
  - **Native fallback on regression:** if rolling committed tok/s drops below measured `k=0` native baseline by `>= 3%` for `2` windows, step down `k -> 0` (native decode) with a cooldown (`128` tokens) before re-probing.
  - **Method composition rule:** cascading two drafters (e.g., `Ngram` proposing when history hits, falling back to `NativeMtp`/`DFlash2` on miss) is allowed **only** when measured combined committed tok/s exceeds the best single method on the active workload with `>= 3%` hysteresis margin — otherwise fall back to the single winner.

### 3.5 Additive Versioned Ext C99 ABI Proposal

Keep `include/zwaan_engine.h` (`47/47`) and ALL `14` existing `zwaan_spec_*` symbols (`51/51` `libzwaan_native_ext.so`) **100% unchanged and binary-compatible** (do not mutate existing struct layouts!). Add additive v2-capable entrypoints using `struct_size` + `abi_version = 2u`:

- `zwaan_spec_session_t` opaque handle wrapping `SpecCapabilityRegistry` + `AdaptiveSpecController` + active `ISpecDrafter`(s).
- `zwaan_spec_probe_capabilities(ctx, draft_path_or_null, out_caps, cap_len, out_count)` — read-only metadata + admission query (zero allocation of weights/KV).
- `zwaan_spec_session_params_t` (`mode`: `OFF=0, AUTO=1, FORCE=2`, `forced_method`, `disabled_mask`, `max_draft_tokens`, `hysteresis_pct`, `max_extra_vram_bytes`, `max_extra_ram_bytes`, `allow_composition`).
- `zwaan_spec_session_create(ctx, draft_path_or_null, params, out_session)` / `_free` / `_generate(...)` / `_get_stats(...)` (per-method `proposals`, `accepted`, `draft_us`, `verify_us`, `rollback_us`, `xfer_us`, `fallback_events`, `active_method`, `active_k`, `committed_tok_s`).
- Existing `zwaan_spec_ngram_generate` becomes a thin caller or stays untouched sharing `ngram_draft_tokens`.

---

## 4. File Map, Honest LOC Budget & Dependencies

Zero new external dependencies (`libggml` only; zero `libllama`/`libgomp`/`libpython`). Every file stays strictly `<1000L` (target `<750L`):

| Phase | New / Modified File | Est. LOC | Purpose |
|---|---|---:|---|
| B1 | `engine/include_internal/zwaan_spec_framework.h` (new) | ~220 | `ISpecDrafter`, `SpecCapabilities`, `StepCostTelemetry`, `AdaptiveSpecController`. |
| B1 | `engine/src/zwaan_spec_controller.cpp` (new) | ~320 | EMA estimator, hysteresis, bounded exploration, native fallback, composition gate. |
| B1 | `engine/src/zwaan_spec_registry.cpp` (new) | ~280 | Target + sidecar GGUF auto-detection (`target_layers`/`extract_layers`, NextN, DFlash2) + `ZwaanResourceBudget` admission. |
| B1 | `engine/src/zwaan_spec_ngram.cpp` (mod) | +40 (`415`) | Thin `NgramDrafter` adapter reusing `ngram_draft_tokens`. |
| B2 | `engine/src/zwaan_qwen2_graph.cpp` (mod) | +25 (`979` -> watch `<980`, or extract helper) | Add `PreNormFinal` & `qwen4exp` `HyperConnResidual` (`-2`) capture hooks (zero overhead when disabled). |
| B2 | `engine/src/zwaan_spec_mtp.cpp` (new) | ~480 | Unified `NativeMtpDrafter` for DeepSeek/GLM/Qwen3.5/MiMo2 `shared_head` + `qwen4exp` `hc_head_*`, using `ZwaanBufferPool`. |
| B3 | `engine/src/zwaan_spec_runner.cpp` + `zwaan_spec_steps.cpp` (mod) | +80 | Accept `target_layers` fallback `extract_layers`; switch `compute_and_extract` to `ZwaanBufferPool`; D2D hidden tap helper. |
| B4 | `engine/src/zwaan_spec_dflash2.cpp` (new) | ~460 | `DFlash2Drafter`: block-local two-tap dynamic depthwise conv, non-causal block attention, pairwise selector lattice + CPU DP walk. |
| B5 | `include/zwaan_spec.h` + `engine/src/zwaan_ext_abi_spec.cpp` (mod) | +140 (`355` / `592`) | Additive `zwaan_spec_session_*` + `zwaan_spec_probe_capabilities` (existing `14` symbols untouched). |
| Tests | `tests/cpp/test_zwaan_spec_controller.cpp`, `test_zwaan_spec_mtp.cpp`, `test_zwaan_spec_dflash2.cpp` | ~900 total | Unit + synthetic parity + ASan/LSan/UBSan + negative/admission tests. |

Total estimated production delta: **~2,000 LOC** (register new `.cpp` files in `engine/CMakeLists.txt` and `.github/workflows/ci.yml` sanitizer list).

---

## 5. Verifiability Matrix & Blockers

| Method | Synthetic Unit + Parity (CPU) | Real Checkpoint Availability | Status / Blocker |
|---|---|---|---|
| Prompt-Lookup N-gram | Ready (`test_zwaan_spec_ngram` `106/0`) | Any target model | Implemented & CPU verified; T4 CUDA `qwen4exp` pending Wave 3B-R2. |
| `AdaptiveSpecController` | Full synthetic latency/acceptance simulation | N/A (policy) | Phase B1; zero external blockers. |
| EAGLE-3 | Ready (`zwaan_spec_runner`) | Public HF checkpoints `[WEB_REPORTED]` (Llama-3.1/3.3, etc.) | Fix `target_layers` vs `extract_layers` alias; device offload & `ZwaanBufferPool` pending. |
| Gemma 4 Assistant | Ready (`zwaan_spec_runner`) | Public Gemma 4 assistant checkpoints `[UNVERIFIED]` | Need real checkpoint GGUF pin + checksum before claiming `VERIFIED_REAL_MODEL`. |
| Native MTP (`qwen4exp`) | Constructible (poisoned `blk.4` fixture exists) | **Already embedded** in `unsloth/Qwen4-35B-A3B-UD-Q4_K_M` (`blk.40`) `[VERIFIED]` | **Blocker:** requires `HyperConnResidual` tap in `zwaan_qwen2_graph.cpp` (which is at `954L` — extract capture helper first to stay `<800L`) + capping MTP MoE weight residency so `blk.40` does not blow VRAM/swap on 16 GB T4. |
| Native MTP (`deepseek2`/`glm4`/`qwen35`/`mimo2`) | Constructible | Embedded in official MTP GGUFs `[WEB_REPORTED]` | Requires `PreNormFinal` tap + `DECODER_MTP` KV slots. |
| DFlash2 | Constructible (tiny conv + selector lattice fixture) | `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF` (Apache-2.0, `Q4_K_M` ~362 MB) `[WEB_REPORTED]` | **Blocker:** no local target `Qwen3.8-*` checkpoint or `Qwen4-35B-A3B` DFlash2 checkpoint verified yet; DFlash2 graph uses `ggml_top_k` & block-boundary `ggml_pad_ext` (verify op coverage on `backend-base` `1579b02` and CUDA SM75 before enabling). |

### Key Open Risks & Explicit Non-Goals
1. **Do NOT assume speculative decoding helps every workload:** on low-acceptance natural text or heavy MoE CPU-offload, batched verify of `k+1` tokens can trigger more unique experts per step and *lose* throughput vs `k=0`. `AdaptiveSpecController` must measure total wall time per committed token and fall back to native `k=0`.
2. **Do NOT claim `VERIFIED_REAL_MODEL` from synthetic parity:** every new adapter lands as `VERIFIED_SYNTHETIC` until run against a pinned real GGUF checkpoint with `greedy_token_exact == true` and matched native baseline.
3. **Thermal & VRAM policy:** `qwen4exp` MTP + trunk + `ExpertCache` must fit strictly within measured `ZwaanResourceBudget` (zero swap increase, zero silent VRAM overrun).
