# Issue `#127` Root-Cause Investigation: `oo=0` vs `oo=1` Divergence & Reset Determinism

- **Date:** `2026-12-30`
- **Status:** **`OPEN` (`Testing`)** — non-ExpertCache reset isolation hardened and CPU-verified; **final closure awaits 2 physical T4 checks** (`order_fresh_512_ec_off`, `n1_cand_replay_eng`).
- **Evidence sources:** Physical Tesla T4 (`SM75`) artifacts from PR `#131` finalization (`layer0_ops_diff.json`, `n3_oo0_vs_oo1_layer_diff.json`, `order_same_proc_2048_to_512.json`, `order_same_proc_512_to_2048.json`, `order_fresh_2048.json`) and local GGML `1579b02` source inspection.

## 1. Layer-0 Operator Divergence (`oo=0` vs `oo=1`, `Qwen4-35B-A3B`, `n_ctx=512`, `pp=64`)

From `layer0_ops_diff.json` (`26/26` named ops aligned identically, `last_eval_used_split_exec=false`, `prefill_sched_splits: 82 vs 121`):

| Op Seq | Name | Op | Buffer `oo=0` | Buffer `oo=1` | `max_abs_diff` | `cosine` |
| ---: | --- | --- | --- | --- | ---: | ---: |
| `0..17` | `inp_embd` .. `ffn_moe_weights-0` | various | identical | identical | **`0.0`** | **`1.000000`** |
| **`18`** | **`ffn_moe_down-0`** | **`MUL_MAT_ID`** | **`CPU`** | **`CUDA0`** | **`0.030684`** (`last_row=0.003074`) | **`0.999640`** |
| `19` | `ffn_moe_out-0` | `ADD` | `CUDA0` | `CUDA0` | `0.005113` | `0.999780` |
| `20..21` | `ffn_act-0`, `ffn_shexp_out-0` | `GLU`/`MUL` | `CUDA0` | `CUDA0` | `0.0` | `1.000000` |
| `23` | `l_out-0` | `ADD` | `CUDA0` | `CUDA0` | `0.006464` | `0.999974` |
| `24` | `result_norm` | `SCALE` | `CUDA0` | `CUDA0` | `2.469168` | `0.990347` |
| `25` | `result_output` | `MUL_MAT` | `CUDA0` | `CUDA0` | `1.891671` | `0.991543` |

In GGML `1579b02`, `ggml_cuda_mul_mat_id()` (`ggml-cuda.cu:2333-2390`) selects quantized `mmvq`/`mmq_few`/`mmq` kernels with `Q8_1` activation quantization and GPU reduction trees, whereas `ggml-cpu` executes CPU `MUL_MAT_ID` dot-product kernels with different quantization/accumulation rounding. All 18 preceding ops (embedding, HyperConn norm/mix, DeltaNet linear attention, MoE routing logits/softmax/weights) are **bit-exact**; the divergence begins cleanly at the first cross-backend `MUL_MAT_ID` (`ffn_moe_down-0`) and crosses a narrow `~0.07` top-1/top-2 margin at `result_output` (`13` vs `220`).

## 2. Creation-Order & Fresh-vs-Reused Matrix (`16/16` PASS, Zero Degeneracy)

Across `order_same_proc_2048_to_512.json`, `order_same_proc_512_to_2048.json`, and `order_fresh_2048.json` (all with `ZWAAN_EXPERT_CACHE_MODE=lfu`, `synthetic-64`):

- **`A_fresh == B_fresh`** across every `n_ctx` (`512`, `2048`) and creation order (`2048->512`, `512->2048`, fresh `2048`): SHA-256 prefix **`f24a000ce052`**, `ttft=1989.49 ms`, `decode=14.972 tok/s`, `max_run_length=3` (`degenerate=false`).
- **`A_reuse_1 == A_reuse_2`**: SHA-256 prefix **`f91c3a3a5618`**, `ttft=1404.39 ms`, `decode=17.929 tok/s` (**`+19.7%`** warmer decode), `max_run_length=3` (`degenerate=false`), differing from `A_fresh` starting at decode step `9` (`198` vs `256`).

## 3. `Qwen2Runner::reset()` State Audit & Fix

Audited every mutable state field in `engine/include_internal/zwaan_qwen2_runner.h` and `engine/src/zwaan_qwen2_lifecycle_seq.cpp:170-236`:
- Properly cleared: `kv_` / `pkv_` (reclaimed), `recr_.clear_all()` + `clear_checkpoints()`, `qsa_dirty_ = true`, `samplers_[s].reset(42, s+1)`, `n_outputs_ = 0`, `output_seq_ids_.clear()`, `cached_decode_` & `cached_mask_*` via `invalidate_cached_graph()`, `cancel_flag_ = false`, `ple_table_.reset_cancel()`, `expert_cache_->flush_promotions()` + `reset_cancel()`, `glm_coord_->poll_reclaim_fences(true)`.
- **Found & hardened:** `hidden_capture_bufs_` was NOT cleared inside `Qwen2Runner::reset()` (neither main path nor `is_z10f_w4_` early return), allowing stale pre-reset hidden rows to remain visible via `captured_hidden()`. Fixed in `zwaan_qwen2_lifecycle_seq.cpp` and verified by `tests/cpp/test_zwaan_reset_determinism.cpp`.
- **Intentionally retained:** Warm GPU `ExpertCache` residency is preserved across `reset()` (avoiding cold promotion penalty; explains `+19.7%` faster decode on `A_reuse_1`/`A_reuse_2` and matches the CPU-vs-CUDA0 `MUL_MAT_ID` mechanism at step 9). We do **not** evict `ExpertCache` or force CPU execution.

## 4. Relationship to `#134`

**Zero shared mechanism with `#134`.** `#134`'s 6 CPU failures were:
1. `test_zwaan_spec_mtp` (`:431,:433,:520`): tests asserted `nt == 1` against the canonical full-prompt (`nt == n_tokens`) hidden-capture contract.
2. `test_zwaan_spec_ngram:792` & `test_zwaan_z43_moe_qsa:569,628`: `1–2 ULP` (`0x1p-24`/`0x1p-23`) drift exclusively under `Standard` (`FA=OFF`, `Z77-FAOFF-01`) slot relocation; **`FlashAttn` (`FA=ON`) is `0.000000e+00 (0x0p+0)` bit-exact** for both `kpool=2` and `kpool=4`.

## 5. Remaining Exit Gates to Close `#127` (`[NOT TESTED]` on T4)

Queued in `docs/validation/v01x-consolidated-gpu-validation-plan.md` Scope 1:
1. `order_fresh_512_ec_off`: verify `A_fresh == A_reuse_1 == A_reuse_2 == B_fresh` bit-exact on physical T4 with `ZWAAN_EXPERT_CACHE_MODE=off`.
2. `n1_cand_replay_eng`: verify teacher-forced `english-ref` fixed-history LFU vs OFF replay against unmodified `llama.cpp 1579b02`.
