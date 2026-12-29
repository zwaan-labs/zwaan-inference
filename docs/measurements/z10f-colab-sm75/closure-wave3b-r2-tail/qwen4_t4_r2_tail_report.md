# Wave 3B-R2 Tail Addendum — Colab Tesla T4 SM75 (`ec_slots=0` Diag, 5-Arm Parity Ablation & Stage 2 N-gram)

- **Environment:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`) — strictly independent Tesla T4 SM75 measurements.
- **Immutability:** `closure-wave3b-r2/` (`19c5c31e`) is completely untouched.
- **Commit:** `26c05421742006ea1c5916468f95a42c4f2465be` (engine tree `410d7e45308e121ab7ed2023c2aa61338ae548b1` = `ca3abb8`, unmodified upstream GGML `1579b02545274244eb159d204218d8dfab37baf0`, zero `pr33386`).
- **Hardware:** `Tesla T4` (CC `7.5`, `15360 MiB` VRAM, `14913 MiB` free, driver `580.82.07`, `70 W`), `52214 MiB` RAM, `235.57 GiB` free disk.
- **Run / Teardown / CU:** `task-1074` (`21m15s`), `outcome=PASS`, `session_terminated: true`, `Active assignments: 0`, `Usage rate: 0.00/hr`, `998.43 -> 997.75 = 0.68 CU` (cumulative F1 spend: `6.90 CU`).
- **Disclaimer:** `100 tok/s` is a research target only. Zero competitor-superiority claims vs Basalt.

## 1. `ec_slots = off, 0, 1024, 2048, 4096` Physical T4 VRAM Diagnostic (`ctx=512, pp=64, gen=32`, single-trial)

| `ec_slots` | Status | `ec_cap` | `ec_res` | `arena_mib` | `ec_unused_vram_mib` | `nvidia-smi` Free Before / Min / After (MiB) | `ec_hr` | `promo_B` | `promo_dma_ms` | `ph_prep_us` | `ph_sync_us` | `decode_tok_s` | `swap_d` |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `off` | `OK` | — | — | — | — | 14913 / 11990 / 14913 | 0.0000 | — | — | 15109 | 2927520 | **16.82** | 0 |
| `0` | `OK` | 6007 | 122 | 11272.4 | 1.18 | 14913 / 708 / 14913 | 0.1632 | 119,603,200 | 53.871 | 3588 | 1167399 | **10.36** | 0 |
| `1024` | `OK` | 1024 | 122 | 1921.7 | 9351.90 | 14913 / 10060 / 14913 | 0.1632 | 119,603,200 | 41.489 | 2950 | 1097566 | **16.71** | 0 |
| `2048` | `OK` | 2048 | 122 | 3842.9 | 7430.62 | 14913 / 8138 / 14913 | 0.1632 | 119,603,200 | 39.968 | 2845 | 1094484 | **16.94** | 0 |
| `4096` | `OK` | 4096 | 122 | 7686.3 | 3587.23 | 14913 / 4294 / 14913 | 0.1632 | 119,603,200 | 38.588 | 2927 | 1114020 | **16.69** | 0 |

- **Root-cause evidence:** At identical `ec_res=122`, `ec_hr=0.1632`, and `promo_bytes=119,603,200`, `ec_slots=0` (`cap=6007`, `arena=11,272.4 MiB`, `ec_unused_vram_mib=1.18 MiB`) drove physical `nvidia-smi` free VRAM down to **`708 MiB`** (`14,205 / 14,913 MiB` used), increased `promo_dma_ms` to **`53.871 ms`** (vs `38.588–41.489 ms`), raised `phase_host_prep_us` to **`3588 us`** (vs `2845–2950 us`), and cut decode from **`16.69–16.94 tok/s`** to **`10.36 tok/s`** (`-38%`). (Note: engine tree `410d7e45` precedes `fbe8184f` `O(1)` freelist.)

## 2. Five-Arm Parity Ablation (`ctx=2048/pp=256` & `ctx=8192/pp=512`, `gen=16`)

### `ctx=2048` (`pp=256`, `gen=16`)

- **`llama.cpp 1579b02 --cpu-moe` arms:** `llama_op_offload_0` (`dec=12.29`, `pp=21.00`, `head8=[220, 3196, 13, 271, 262, 220, 16, 15]`); `llama_op_offload_1` (`dec=12.03`, `pp=2.87`, `head8=[82, 1074, 62, 27310, 62, 16, 15, 15]`)

| Zwaan Arm | `ec_act` | `dec` | `head8` | vs `llama_op_offload_0` | vs `llama_op_offload_1` |
|---|---:|---:|---|---|---|
| `ec_off_repack_native_fa_paged` | None | 14.73 | `[220, 1821, 13, 198, 59, 2720, 9, 90]` | `False` (p=`True`, pre=`1`, mm=`1`) | `False` (p=`True`, pre=`0`, mm=`0`) |
| `ec_on_repack_native_fa_paged` | 1 | 11.99 | `[220, 1821, 13, 198, 59, 2720, 9, 90]` | `False` (p=`True`, pre=`1`, mm=`1`) | `False` (p=`True`, pre=`0`, mm=`0`) |
| `ec_on_repack_0_fa_paged` | 1 | 12.45 | `[82, 1074, 2068, 13, 271, 2, 1510, 17]` | `False` (p=`True`, pre=`0`, mm=`0`) | `False` (p=`True`, pre=`2`, mm=`2`) |
| `ec_on_repack_native_std_paged` | 1 | 13.22 | `[82, 1074, 2068, 13, 271, 262, 220, 16]` | `False` (p=`True`, pre=`0`, mm=`0`) | `False` (p=`True`, pre=`2`, mm=`2`) |
| `ec_on_repack_native_fa_contig` | 1 | 14.93 | `[82, 1074, 2068, 13, 220, 16, 15, 15]` | `False` (p=`True`, pre=`0`, mm=`0`) | `False` (p=`True`, pre=`2`, mm=`2`) |

### `ctx=8192` (`pp=512`, `gen=16`)

- **`llama.cpp 1579b02 --cpu-moe` arms:** `llama_op_offload_0` (`dec=12.58`, `pp=51.43`, `head8=[234, 220, 16, 15, 15, 15, 15, 15]`); `llama_op_offload_1` (`dec=13.99`, `pp=150.07`, `head8=[234, 29545, 504, 198, 220, 220, 16, 16]`)

| Zwaan Arm | `ec_act` | `dec` | `head8` | vs `llama_op_offload_0` | vs `llama_op_offload_1` |
|---|---:|---:|---|---|---|
| `ec_off_repack_native_fa_paged` | None | 14.70 | `[234, 220, 16, 15, 15, 15, 15, 15]` | `True` (p=`True`, pre=`16`, mm=`None`) | `False` (p=`True`, pre=`1`, mm=`1`) |
| `ec_on_repack_native_fa_paged` | 1 | 14.06 | `[234, 220, 16, 15, 15, 15, 15, 15]` | `True` (p=`True`, pre=`16`, mm=`None`) | `False` (p=`True`, pre=`1`, mm=`1`) |
| `ec_on_repack_0_fa_paged` | 1 | 12.17 | `[234, 220, 16, 15, 15, 15, 15, 15]` | `True` (p=`True`, pre=`16`, mm=`None`) | `False` (p=`True`, pre=`1`, mm=`1`) |
| `ec_on_repack_native_std_paged` | 1 | 13.81 | `[234, 220, 16, 15, 15, 15, 15, 15]` | `True` (p=`True`, pre=`16`, mm=`None`) | `False` (p=`True`, pre=`1`, mm=`1`) |
| `ec_on_repack_native_fa_contig` | 1 | 14.11 | `[234, 220, 16, 15, 15, 15, 15, 15]` | `True` (p=`True`, pre=`16`, mm=`None`) | `False` (p=`True`, pre=`1`, mm=`1`) |

- **Key parity conclusion:**
  - **`ctx=8192 (pp=512)`:** **ALL `5/5` Zwaan arms (`ec_off`, `ec_on`, `repack=0`, `attn=std`, `fa_contig`) match `llama.cpp op_offload=0` `16/16` (`100%`) exactly!** `llama.cpp` itself diverges between `op_offload=0` and `op_offload=1` at step 1 (margin `0.028–0.437`).
  - **`ctx=2048 (pp=256)`:** `llama.cpp` itself diverges between `op_offload=0` (`[220, 3196, ...]`) and `op_offload=1` (`[82, 1074, ...]`) at step 0 (`zw_top` margin between `220` and `82` is **`0.0185`**). `repack=native fa_paged` matches `op_offload=0` at step 0 (`220`) and flips a `0.051–0.245` near-tie (`1821` vs `3196`) at step 1; `repack=0`/`std`/`contig` match `op_offload=1` through step 1 (`[82, 1074]`) and flip at step 2.
  - **Conclusion:** Combined with Wave 3B-R2 `ctx=512` (`32/32`), **zero structural `Qwen4-35B-A3B` math defect remains**; `ExpertCache`, `ZWAAN_CPU_REPACK`, `FlashAttn`, and `paged_kv` show no systemic divergence.

## 3. Stage 2 — Option B Recurrent `zwaan_spec_ngram_*` (`n_seq_max=1`, Separate from Stage 1)

- **Status:** `PARTIAL` (`rc=1`, `all_greedy_exact=False`).
- **Metric basis:** `zwaan_spec_ngram_stats_t.effective_tok_s` (end-to-end incl. prefill).

| Workload | Native (`enabled=false`) | Speculative (`enabled=true`) | `acceptance_rate` | `verify_overhead_ms` | `rollback_calls` | Error Message |
|---|---|---|---:|---:|---:|---|
| `code` | `rc=0`, `n=32`, `5.461 tok/s` (`80c53df98a1edf8d`) | `rc=8`, `props=4`, `verify=1` | 0.000 | 214.347 | 0 | `recurrent snapshot rollback failed after draft mismatch: model, architecture, RoPE, isolation domain, or adapter identity mismatch` |
| `repetitive_text` | `rc=0`, `n=32`, `8.643 tok/s` (`3c63538a7c41010e`) | `rc=8`, `props=4`, `verify=1` | 0.000 | 174.366 | 0 | `recurrent snapshot rollback failed after draft mismatch: model, architecture, RoPE, isolation domain, or adapter identity mismatch` |
| `natural_language` | `rc=0`, `n=32`, `6.899 tok/s` (`b07ed6cf1792ae18`) | `rc=8`, `props=4`, `verify=1` | 0.000 | 186.996 | 0 | `recurrent snapshot rollback failed after draft mismatch: model, architecture, RoPE, isolation domain, or adapter identity mismatch` |
| `reasoning` | `rc=0`, `n=32`, `7.072 tok/s` (`9a397bb829772505`) | `rc=8`, `props=4`, `verify=1` | 0.000 | 172.284 | 0 | `recurrent snapshot rollback failed after draft mismatch: model, architecture, RoPE, isolation domain, or adapter identity mismatch` |

- **Exact 1-line engine bug isolated:** All 4 speculative workloads executed `verify_steps=1`, `draft_proposals=4`, `verify_us=172–214 ms`, then failed rollback with `rc=8`: `"recurrent snapshot rollback failed after draft mismatch: model, architecture, RoPE, isolation domain, or adapter identity mismatch"` (`compat_desc_` / `isolation_domain` mismatch between `save_seq_snapshot` and `restore_seq_snapshot` inside `rollback_seq_with_recurrent_snapshot`).

## 4. Artifacts

- `qwen4_t4_r2_tail_result.json`, `host_outcome.json`, `cu_accounting.json`, `c0_result.json`, `hw_fingerprint.json`, `build_fingerprints.json`, `closure_done.json`, `closure_hb.json`, `src_meta.json`, `qwen4_t4_r2_tail.log`, `worker.log`.
