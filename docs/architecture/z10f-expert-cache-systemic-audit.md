# Z10-Final Systemic Heterogeneous `ExpertCache` & All-MoE Disable-Condition Audit

**Scope:** Systemic audit of every global disable condition and executor gate across `ExpertCache`, `MoESplitDecodeExecutor`, `MoESplitHybridExecutor`, `MoESplitPrefill`, and `Qwen2Runner::create`. Not Qwen4-only — covers DeepSeek V2/V3, Llama 4, GLM, Hunyuan, Granite, MiniMax, BailingMoE, Nemotron, Arctic, Qwen2/3/4 MoE, OLMoE, Mixtral, and Gemma-4 MoE.

---

## 1. Disable-Condition Inventory (Before -> After)

| Location | Condition | Previous Behavior | Wave 3C Behavior |
|---|---|---|---|
| `zwaan_expert_cache.cpp:394-398, 419-424, 447-451` | Different `fused`, quant type (`t_gu`/`t_g`/`t_u`/`t_d`/`t_ds`), `ne[0]`/`ne[1]`, `has_ds`, or `ne[2]` across MoE layers | Global abort `non_uniform_expert_shapes` (`ec_active=0`, idle VRAM) | **Eliminated:** grouped into 1..K pools keyed by 20-field `ExpertGroupKey`; variable `ne[2]` tracked via `layer_n_experts_[il]` and `layer_lookup_offset_[il]` |
| `zwaan_expert_cache.cpp:390, 414, 443` | Missing raw GGUF descriptor or mismatched `ne[2]` on one layer | Global abort `missing_raw_expert_desc` | **Per-layer downgrade:** `FallbackCpu` (`missing_raw_expert_desc`), remaining layers still cached |
| `zwaan_expert_cache.cpp:407, 436, 465` | `nbytes != stride * n_experts` on one layer | Global abort `non_contiguous_expert_tensor` | **Per-layer downgrade:** `FallbackCpu` (`non_contiguous_expert_tensor`), remaining layers still cached |
| `zwaan_expert_cache.cpp:471` | Missing/malformed `ffn_down_exps.scale` on one layer | Global abort `missing_raw_expert_scale` | **Per-layer downgrade:** `FallbackCpu` (`missing_raw_expert_scale`), remaining layers still cached |
| `zwaan_expert_cache.cpp:478-481` | Any layer's routed experts already on GPU | Global abort `experts_already_on_gpu` | **Per-layer classification:** `AlreadyOnGpu` (direct GPU `mul_mat_id` in split-exec/hybrid/prefill); mixed GPU/CPU inside one layer degrades to `FallbackCpu` (`mixed_device_expert_tensors`). Global `experts_already_on_gpu` emitted ONLY when ALL MoE layers are already on GPU |
| `zwaan_expert_cache.cpp:554-557` | Largest group cannot fit `>=1` slot in `net_available_bytes` | Global abort `below_one_slot` | **Partial admission:** groups that fit `>=1` slot admit under `admitted_partial_fallback`; 0-slot groups degrade per-layer to `FallbackCpu` (`group_below_one_slot`) |
| `zwaan_moe_split_exec.cpp:210-219` | Dense FFN layer (`!lw.ffn_gate_inp && ffn_gate/up/down`) in MoE model | Executor init declined (dropped cache!) | **Supported:** `DenseFfn` branch runs `ops::build_dense_ffn` on GPU inside `MoESplitDecodeExecutor` and `MoESplitPrefill` |
| `zwaan_moe_split_hybrid.cpp:112-115` | Dense FFN layer in hybrid MoE model | Executor init declined | **Supported:** `DenseFfn` branch runs `ops::build_dense_ffn` on GPU inside `MoESplitHybridExecutor` |
| `zwaan_qwen2_create.cpp:938, 951, 954` | Split/hybrid executor declined or `ZWAAN_HYBRID_SPLIT=0` | Silent `expert_cache_->destroy()` wiped diagnostics | **Replaced:** `release_arena_with_reason(reason, detail)` frees 100% arena/staging VRAM (`arena_vram_bytes == 0`) while preserving `status_reason`, `detail_reason`, budgets, `unused_vram_bytes`, and layer dispositions |
| `zwaan_expert_cache.cpp:504` | ARGETRC v1 profile on variable-`n_experts` model | Would mis-index flat `l * n_experts + e` | **Guarded fail-closed:** `profile_rejected` with `detail_reason="ARGETRC v1 requires uniform per-layer n_experts"` |

---

## 2. Remaining Executor Gates (Genuinely Unsupported Classes)

| Gate | Location | Exact Runtime Reason / Detail | Rationale |
|---|---|---|---|
| `cfg.expert_cache.mode == Off` | `zwaan_qwen2_create.cpp:865` | `disabled` | Default safe opt-in contract |
| `!r->gpu_backend_` | `zwaan_qwen2_create.cpp:865` | not invoked | CPU-only run has no VRAM arena benefit |
| `r->is_z10f_hybrid_` | `zwaan_qwen2_create.cpp:865` | not invoked | Z10F specialized hybrid path (non-split runtime graph) |
| `ZWAAN_HYBRID_SPLIT=0` | `zwaan_qwen2_create.cpp:923-924` | `hybrid_split_disabled_by_env` / `ZWAAN_HYBRID_SPLIT=0` | Explicit operator toggle |
| `is_hybrid_arch`, `arch.hybrid.enabled`, `gated_q_proj`, `mla.present`, `hc.enabled`, `indexer.enabled`, `ple_ngram.enabled`, `ple_dim > 0` | `zwaan_moe_split_exec.cpp:203-208` | `split executor unsupported for hybrid/PLE/MLA/HC/QSA/gated-Q/invalid n_expert_used` | Hybrid models route to `MoESplitHybridExecutor`; MLA/HC/PLE require specialized graph stages |
| `n_expert_used <= 0 \|\| n_expert_used > 32` | `zwaan_moe_split_exec.cpp:205`, `zwaan_moe_split_hybrid.cpp:63-64` | invalid `n_expert_used` | Fixed 32-entry stack routing buffer / `RoutingRingEntry` cap |
| `!lw.on_gpu \|\| !lw.wq \|\| !lw.wo \|\| lw.wqkv \|\| lw.wqkv_z \|\| lw.wqkv_gate \|\| lw.ssm_in \|\| lw.per_layer_inp_gate \|\| lw.per_layer_proj` | `zwaan_moe_split_exec.cpp:212-214` | `split executor unsupported attention/non-expert layer layout` | Requires split Q/O tensors resident on GPU; fused QKV/SSM/PLE layers belong on hybrid or monolithic scheduler |
| `Gemma4Moe` missing shared FFN / norm / `ffn_gate_inp_s` | `zwaan_moe_split_exec.cpp:220-225` | `missing required Gemma4 shared FFN or router scale tensors` | Incomplete weights |
| `arch.any_swa_layer` (hybrid) | `zwaan_moe_split_hybrid.cpp:67-69` | `hybrid split executor does not yet support SWA layers` | Hybrid SWA ring/mask staging not yet wired |
| Multiple `ple_layer_idx` (hybrid) | `zwaan_moe_split_hybrid.cpp:96-98` | `hybrid split executor currently supports one PLE-ngram injection layer` | Single async PLE prefetch slot |
| `hc.enabled` missing head/layer tensors | `zwaan_moe_split_hybrid.cpp:73-75, 109-111` | `missing HyperConn head/layer tensors` | Incomplete weights |
| `host_pressure == CRITICAL` | `zwaan_expert_cache_groups.cpp:64-67` | `host_pressure_critical` | Safety net against host OOM during staging/DMA |
| `free_vram_bytes <= reserved` | `zwaan_expert_cache_groups.cpp:108-112` | `insufficient_vram` | Live VRAM reserve safety |
| `total_admitted_slots == 0` | `zwaan_expert_cache_groups.cpp:234-237` | `below_one_slot` | Not even smallest group fits 1 slot |
| `all_cached_groups_hold_all() == false` and `n_tokens > 256` | `zwaan_moe_split_prefill.cpp:332-336`, `zwaan_qwen2_eval_split.cpp:384-393` | fallback to monolithic | Partial-hit compaction buffer bounded to `n_tokens <= 256` |

---

## 3. Byte-Budget Heterogeneous Architecture (`zwaan_expert_cache_groups.cpp`)

- **Grouping key (`ExpertGroupKey`, 20 fields):** `{fused, t_gu, ne_gu0, ne_gu1, t_g, ne_g0, ne_g1, t_u, ne_u0, ne_u1, t_d, ne_d0, ne_d1, has_ds, t_ds, gu_stride, g_stride, u_stride, d_stride, ds_stride}`.
- **`K == 1` invariance:** `compute_grouped_expert_cache_budget()` delegates directly to `compute_expert_cache_budget()`, `compute_vram_pressure_group_targets()` delegates directly to `compute_vram_pressure_target_slots()`, `layer_lookup_offset_[il] == il * n_experts_` when uniform, `arena_slot_index(s) == s`, and tensor names remain `"ec_arena_*"`. Zero regression on uniform models.
- **`K > 1` allocation:**
  1. Compute `gross = free_vram - reserved`, `net = floor(gross * (1 - clamp(alloc_overhead_frac, 0, 0.50)))` once using `max(group.piece_sum)` for host-pressure evaluation and pinned staging buffer sizing.
  2. When `max_slots_cap > 0`, apportion per-group caps proportionally to `total_experts` (largest-remainder).
  3. Iteratively distribute `remaining_bytes` proportionally to remaining group demand (`(eff_cap[g] - slots[g]) * slot_bytes[g]`). Groups with `slot_bytes[g] > remaining_bytes` are excluded so smaller groups still admit. If no group earns `>=1` slot proportionally, grant `+1` slot to the best-remainder fitting group (tie-break smallest `slot_bytes`).
  4. Guarantee `sum(slots[g] * slot_bytes[g]) <= net` and `unused_vram_bytes = net - used_bytes`.
- **Single contiguous arena & disjoint slots:** ALL active groups' SoA tensors are allocated inside ONE `arena_buf_` + `arena_ctx_` at aligned offsets (`max(buft_align, 32)`). Flat `slots_[0..total_cap-1]` partitions into disjoint `[g.slot_base, g.slot_base + g.capacity)` slices. `lookup_and_acquire()` returns `global_slot`; executors translate to group-local index via `arena_slot_index(global_slot)` while keeping `global_slot` for `release_acquired_slots()`.
- **Per-group isolation:** LFU victim scanning (`g.victim_scan_cursor`), shadow tail (`g.shadow_slots`, `g.shadow_cursor`), prefill free-slot fill, ARGETRC pinning, `copy_expert_sync_on_backend`, `resize_slots()`, and byte-proportional `enforce_vram_reserve()` are all strictly bounded to each layer's group range.

---

## 4. Observability

- `ExpertCacheStats` adds: `detail_reason`, `unused_vram_bytes`, `post_init_free_vram_bytes`, `num_groups`, `active_groups`, `total_moe_layers`, `cached_layers`, `fallback_cpu_layers`, `already_gpu_layers`, `dense_layers`, `heterogeneous`, `min_slot_bytes`, `max_slot_bytes`, `groups` (`ExpertGroupStats[]`), `layers` (`ExpertLayerStats[]`).
- `Qwen2Runner::create` calls `log_expert_cache_summary(...)` emitting one `[zwaan-native] expert_cache: ...` line on `stderr` when `cfg.expert_cache.mode != Off` (suppressed when `ZWAAN_QUIET_LOGS=1`; note `Qwen2ContextConfig` has no `quiet_logs` field in current internal header).
- `z5_native_bench` JSON emits `ec_groups`, `ec_active_groups`, `ec_cached_layers`, `ec_fallback_cpu_layers`, `ec_already_gpu_layers`, `ec_dense_layers`, `ec_unused_vram_mib`, `ec_detail_reason`, `ec_group_stats`, `ec_layer_hit_rates`, `ec_promo_bytes`, `ec_promo_dma_ms` alongside existing `sd_*` fields.
