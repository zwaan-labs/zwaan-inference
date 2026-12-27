# Wave 3B — Colab Tesla T4 SM75 Validation (`Qwen4-35B-A3B` + Wave 3A Fix Retest)

- **Environment:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`) — strictly independent Tesla T4 SM75 measurements, never merged into or labeled as RTX 3050 Ti results.
- **Runner / Source Commit:** `478e08d5c34e8bf5cc71342503443fcae50f6bb1` (integrated base `e6fd642e4aff356b0559cc6df8283ed3caea9d8e`, engine tree `602d61579647f7ec5c04960e3676e4ae54eebc83`)
- **GGML Revision:** `1579b02545274244eb159d204218d8dfab37baf0` (unmodified upstream `1579b02`, zero `pr33386` patches)
- **Hardware:** `Tesla T4` (CC `7.5`, `15360 MiB` VRAM, `14913 MiB` free, driver `580.82.07`, `70 W`), 8 logical CPUs, `52214 MiB` RAM, `235.57 GiB` free disk.
- **Session & CU:** `zwaan-z10f-qwen4-sm75` (`task-897`, `20m13s`), `outcome=PASS`, `session_terminated: true`, `Active assignments: 0`, `Usage rate: 0.00/hr`, `1000.00 -> 999.46 = 0.54 CU` (cumulative F1 spend: `5.19 CU`; external balance shifted from `3817.15` to `1000.00 CU` before launch).
- **Disclaimer:** `100 tok/s` is a research target only (not a pass/fail gate). Zero competitor-superiority claims vs Basalt.

## 1. Pre-Flight Capacity Gate

- Passed: **`True`** — `MemTotal=50.99 GiB >= 40.0 GiB`, `MemAvailable=49.53 GiB`, `disk_free=235.57 GiB >= 45.0 GiB`.
- All 6 small Wave 3A retest GGUFs were deleted immediately after testing prior to downloading Qwen4-35B-A3B shards (`32.77 GiB`).

## 2. Wave 3A Fixes Retest (`--retest-wave3a-fixes`)

| Item | Kind | CPU | GPU (SM75) | Wave 3A -> 3B | Exact Outcome / Diagnostic |
|---|---|---|---|---|---|
| `modernbert` | `encode` | `LOAD_FAIL` | `LOAD_FAIL` | FAIL -> LOAD_FAIL | `bert: invalid encoder metadata dimensions (nl=0, ne=768, nf=0, nh=0, hkv=0, hd=0, nv=50368)` |
| `flan_t5_small` | `encdec` | `OK` | `OK` | FAIL -> **OK** | vocab=32128, finite=True, rollback_rc=0, cross_kv_bytes=0 |
| `qwen2vl_2b_mm` | `mm` | `FAIL` | `FAIL` | LOAD_FAIL -> ENCODE_CRASH | Passed `clip.projector_type` load & admission; `SIGABRT` (`exit_code=-6`) inside `zwaan_mm_encode_media+0xf99` on CPU & GPU. |
| `bitnet_i2s` | `gen` | `FAIL` | `FAIL` | GGML_REJECT -> ARCH_UNSUPPORTED | Passed raw enum-36 `I2_S -> TQ2_0` intercept; rejected by `unsupported native architecture 'bitnet-b1.58'` (CPU & GPU). |
| `mobilellm` | `gen` | `OK` | `OK` | FAIL -> **OK** | CPU 88.44 dec / 371.13 pp (rss 534.4 MiB); GPU 242.98 dec / 5455.79 pp (vram_d 272 MiB, ttft 11.73 ms, swap_d 0) |
| `#39 qwen2_q40` | `kv-reuse` | — | `OK` | FAIL -> **OK** | `host_blocks=32`, `mig_rc=[0, 0]`, `rep_vs_mig_mad=0.0` (bit-exact), `mig_d2h=8`, `mig_h2d=8`, `reused_full=128`, `reused_part=64`, `prefix_hits=12`, `cow_copies=0`, `incompat_rc=[1, 1]`, `first_vs_second_mad=0.1931019` (follow-up note from `#305`). |

## 3. Stage 1 — `Qwen4-35B-A3B UD-Q4_K_M` Native (`32.77 GiB`, Unmodified `1579b02`)

- **Model shards:** `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad` (`00001-of-00002.gguf` `23,664,328,800 B` + `00002-of-00002.gguf` `11,520,258,240 B`).
- **Architecture telemetry:** `arch=qwen4exp`, `n_layers=41`, `n_embd=2048`, `n_experts=256`, `n_experts_used=8`, `vocab=248320`, `kv=f16`, `paged_kv=1`, `using_fa=1`, `repack_native_q4k_tensors=48`.
- **Dynamic EC slot sweep (`[0, 512, 1024]` -> selected `512`):**
  - slots=0: `15.6780 tok/s` (`OK`), slots=512: `16.3593 tok/s` (`OK`), slots=1024: `15.4881 tok/s` (`OK`)
  - **Key finding:** On all 3 sweep settings, `ec_active=0`, `ec_cap=0`, `ec_res=0`, `ec_arena_mib=0`, **`ec_reason="non_uniform_expert_shapes"`** (mixed quant shapes in `UD-Q4_K_M`). Even with zero VRAM expert cache, pure CPU mmap + native `Q4_Kx8` (`48` tensors) delivered `15.33–16.35 tok/s` warm decode with `swap_delta_mib=0` on every trial.
  - Because `ec_active=0`, split-dispatch `critical_path_ms` timers remained `null` and per-layer EC hit rate was `0.0`.

| `ctx` | `pp` | Kind | `n` | Zwaan Decode (tok/s) | Zwaan Prefill (tok/s) | TTFT (ms) | ITL p50/p95/p99 (ms) | RSS (MiB) | VRAM Δ (MiB) | `swap_d` | `llama.cpp --cpu-moe` Dec / PP / TTFT | Greedy Parity vs `llama.cpp` |
|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| 512 | 64 | cold | 1 | 7.051 | 37.761 | 1694.8 | 131.25/267.30/413.33 | 13061.7 | 2770 | 0 | — | — |
| 512 | 64 | warm | 3 | 15.811 | 46.524 | 1445.0 | 61.08/72.31/84.05 | 13067.6 | 2770 | 0 | 13.612 / 2.141 / 29899.2 ms | `False` (prefix=`7`, mm=`7`) |
| 2048 | 256 | cold | 1 | 14.068 | 21.256 | 12043.7 | 63.26/103.05/165.72 | 20446.7 | 2802 | 0 | — | — |
| 2048 | 256 | warm | 3 | 16.349 | 62.583 | 4091.0 | 59.57/68.30/89.37 | 20454.7 | 2802 | 0 | 15.250 / 86.249 / 2968.2 ms | `False` (prefix=`0`, mm=`0`) |
| 8192 | 512 | cold | 1 | 12.322 | 34.299 | 14927.5 | 69.23/110.23/159.93 | 15713.4 | 3024 | 0 | — | — |
| 8192 | 512 | warm | 3 | 15.334 | 71.547 | 7178.4 | 63.08/77.44/81.49 | 15723.3 | 3024 | 0 | 13.312 / 148.018 / 3459.0 ms | `False` (prefix=`0`, mm=`0`) |

### Host vs Active Expert Load & Hardware Envelope (warm `ctx=512` trial 0)

- **Total host-resident weights (`total_host_expert_bytes`):** `25,325,207,552` B (`cpu_mmap_mib=24152`, `exp_mmap_mib=12832`, `exp_mmap_logical_mib=19744`, `exp_repack_anon_mib=6912`, `host_reclaimed_mib=9381.04`, `repack_madv_mib=6911.81`, `repack_fadv_mib=2159.94`).
- **Active CPU experts/token (`ec_hit_rate=0.0`):** `328.0` experts/tok, estimated `791,412,736` B/tok (`estimated_from_host_total_and_hit_rate`).
- **Hardware probes & transfer telemetry:** PCIe H2D `11.90 GB/s`, DDR BW `32.21 GB/s`, CPU MoE `284.37 GF/s`, GPU MoE `5264.94 GF/s`; `load_ms=3439.66`, `dma_h2d_mib=0`, `kv_mib=11`, `recr_mib=63.0938`, `tx_backup_mib=63.0938`, `ws_gpu_mib=144.282`.
- **Greedy parity note vs `llama.cpp 1579b02 --cpu-moe`:** `ctx=512` matched the first **7 tokens** (`[13, 198, 256, 220, 16, 16, 16]` vs diverging at idx 7: `13` vs `735`). `ctx=2048` and `ctx=8192` diverged at token 0 (`matched_prefix_len=0`). Needs a follow-up logit-diff audit on `qwen4exp` (reported honestly as `False`).

## 4. Stage 2 — Unconditional Opt-In `zwaan_spec_ngram_*` (Separate from Stage 1)

- **Status:** `PARTIAL` (exit code `1`, `all_greedy_exact=False`).
- **Symbols detected:** `['zwaan_spec_ngram_default_params', 'zwaan_spec_ngram_draft', 'zwaan_spec_ngram_generate']` (LP64 `32B`/`80B` and default-OFF `draft_len==0` check passed).
- **Metric basis:** `zwaan_spec_ngram_stats_t.effective_tok_s` (end-to-end including prefill; strictly separate from Stage 1 `decode_tok_s`).

| Workload | `prompt` | Native (`enabled=false`) | Speculative (`enabled=true`) | `acceptance_rate` | `verify_overhead_ms` | `rollback_calls` | Greedy Exact |
|---|---:|---|---|---:|---:|---:|---|
| `code` | 47 | `rc=0`, `n=32`, `5.148 tok/s` (`6215.9 ms`, `2195c1550bb2cf21`) | `rc=8` (`ZWAAN_STATUS_UNSUPPORTED`), `n=0` | 0.000 | 0.000 | 0 | `False` |
| `repetitive_text` | 17 | `rc=0`, `n=32`, `8.787 tok/s` (`3641.9 ms`, `40b754c7e91d7a88`) | `rc=8` (`ZWAAN_STATUS_UNSUPPORTED`), `n=0` | 0.000 | 0.000 | 0 | `False` |
| `natural_language` | 26 | `rc=0`, `n=32`, `7.190 tok/s` (`4450.7 ms`, `34e6460edc32134b`) | `rc=8` (`ZWAAN_STATUS_UNSUPPORTED`), `n=0` | 0.000 | 0.000 | 0 | `False` |
| `reasoning` | 30 | `rc=0`, `n=32`, `7.774 tok/s` (`4116.4 ms`, `fb1dcdde2c7265a4`) | `rc=8` (`ZWAAN_STATUS_UNSUPPORTED`), `n=0` | 0.000 | 0.000 | 0 | `False` |

- **Root-cause note on `rc=8`:** `Q4_NGRAM_PROBE_CPP` did not print `zwaan_spec_last_error_message()`. The native arm (`k==0`, using `zwaan_eval_prefill` + `zwaan_eval_decode`) passed `4/4`. The speculative arm (`enabled=true`) additionally invokes `zwaan_eval_batch` (multi-token `logits_mask=1`) and `zwaan_kv_rollback` (`engine/src/zwaan_spec_ngram.cpp:234,263`) on hybrid recurrent `qwen4exp` (`recr_mib=63.09 MiB`) — exact site unverified until error text is logged (follow-up item).

## 5. Artifacts

- `qwen4_t4_result.json`, `host_outcome.json`, `cu_accounting.json`, `c0_result.json`, `hw_fingerprint.json`, `build_fingerprints.json`, `closure_done.json`, `closure_hb.json`, `src_meta.json`, `qwen4_t4.log`, `worker.log`.
