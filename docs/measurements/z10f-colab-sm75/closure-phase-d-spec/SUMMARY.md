# Phase D Step 2 — ModernBERT Cosine, EC A/B/A & v2 Spec Matrix (Colab Tesla T4 SM75)

- **Environment:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`, `zero_competitor_claims: true`)
- **Note:** `100 tok/s` is a research target only; native and speculative metrics remain strictly separated.
- **Run:** `task-1257` | session `zwaan-z10f-phase-d-spec-sm75` | runner `e53aba522c0452b75bfa1f640e4675c8ecac9b06` | base `b4751be0f840b9e9b929194907d5e2eb8e0f4e33` | engine tree `5d0105349cc758b67bcfa8357b3fd681c6c2249f`
- **Duration / Outcome:** `17m56s` | **`PASS`** (`closure_done.json`: `rc=0`, `host_outcome.json`: `outcome=PASS, error=null`, `session_terminated=true`)
- **Hardware:** Tesla T4 (SM 7.5, 15360 MiB), Intel Xeon @ 2.00 GHz (8 vCPU, AVX-512F/BW/VL), 50.99 GiB RAM (see `hw_fingerprint.json`)

## CU Accounting & Termination

- Prior Phase D Part 1 end balance: `996.23 CU` | Delayed billing settle: `0.00 CU`
- Run `task-1257`: `996.23 -> 995.62 CU` (**delta `0.61 CU`**)
- Cumulative F1 delta: `8.42 + 0.00 + 0.61 = 9.03 CU`
- `session_terminated`: `true` | Live post-run (`2026-12-28T21:40+03:00`): `No active sessions found on server.`, `Active assignments: 0`, `Usage rate: 0.00/hr`

## 2a — ModernBERT CPU-vs-GPU Exact 768-Dim Cosine

- Model: `ChrisGVE/gte-modernbert-base-Q8_0-GGUF @ 635457715e59347f0a2bb90c76ab665c90baca29` (`gte-modernbert-base-Q8_0.gguf`, `160208064 B`, sha256 `ddae471b78b3380e3e0db99b14ca588428b6592d3df9f6b3d571359087ae8c1f`, `sha256_match: true`)
- Result: **`OK` (`>= 0.99` gate PASS)** — `dim=768`, `arch_cpu=2`, `arch_gpu=2`, `finite_cpu=true`, `finite_gpu=true`, `norm_cpu=1.0`, `norm_gpu=1.0`
- **`cosine_sim = 0.99276699`** | `max_abs = 0.01617046` (`max_abs_idx=250`) | `l2_diff = 0.12027474`
- `cpu_head4`: `[0.046058, 0.05475, 0.018581, 0.064016]` | `gpu_head4`: `[0.036394, 0.063074, 0.014125, 0.062936]`

## 2b — `ec_slots` A/B/A Order-Controlled Check (`2048 -> 0 -> 2048`)

- Model: `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad` (`trunk_layers_check`: **PASS** `40/40/320.0`), `ctx=512, pp=64, gen=32`, single warm trial each.

| Order / Label | `ec_slots` (`cap/res`) | `dec tok/s` | `pp tok/s` (`ttft ms`) | `itl_p50 / p95 ms` | `load_ms` | `majflt / minflt` | `repack_fadv_mib` (`ev/sk`) | `sd_total / cpu_miss / d2h / gpu_ser / lm_head ms` | `hr / dma_ms / ev_alloc` | `free_post_init / smi_min MiB` | `ov` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `aba_1_2048` | `2048` (`2048/310`) | `6.9377` | `37.7760` (`1694.20`) | `127.80 / 239.44` | `22407.9` | **`10801 / 7155`** | `6911.81` (`48/0`) | `4429.11 / 3134.90 / 387.52 / 71.40 / 117.41` | `0.2873 / 177.19 / 586` | `8223.81 / 8138` | `0` |
| `aba_2_0` | `0` (`5238/310`) | **`16.6770`** | `38.6864` (`1654.33`) | `59.18 / 71.96` | `11324.0` | `1099 / 10922` | `6191.83` (`43/5`) | `1821.01 / 809.60 / 175.69 / 34.18 / 81.70` | `0.2873 / 120.90 / 586` | `2237.81 / 2152` | `0` |
| `aba_3_2048` | `2048` (`2048/310`) | **`17.1727`** | `54.5485` (`1173.27`) | `56.71 / 68.40` | `4368.43` | `612 / 10991` | `3743.90` (`26/22`) | `1766.78 / 777.77 / 187.74 / 35.94 / 82.36` | `0.2873 / 99.73 / 586` | `8223.81 / 8138` | `0` |

- **Root cause resolved:** The Part 1 `ec_slots=0` `-28.4%` drop was an **OS page-cache coldness / `majflt` order artifact**, not a VRAM-arena regression. Here `aba_1_2048` (first run) took `majflt=10801` (`sd_cpu_miss=3134.9 ms`, `6.94 tok/s`), while warm **`aba_2_0` (`16.6770`) trailed warm `aba_3_2048` (`17.1727`) by only `-2.9%`** (identical `hr=0.2873`, `budget=5`, `ev_alloc=586`, `promo_B=290193408`, `ov=0`, `swap=0`).

## 2c — Real `zwaan_spec_session_*` (v2 Ext ABI `57/57`) Competitive Matrix

- Companion download: `unsloth/Qwen4-35B-A3B-GGUF @ b068eeccbecff93347583944ec4d42bca763b8ce` `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`240357440 B`, sha256 `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca`)
- `zwaan_spec_probe_capabilities`:
  - `draft_path = NULL` (`rc=0, count=2`): `ngram` (`admitted=true`), `native_mtp` (`admitted=true, requires_hidden_capture=true, requires_own_kv=true, tap_layers=[-2], est_kv=2097152, est_scratch=524288`).
  - `draft_path = dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`rc=0, count=3`): adds `dflash2` (`admitted=true, has_pairwise_selector=true, parallel_block_size=8, tap_layers=[20,24,28,32,36], est_weight=229405696, est_scratch=2097152`).
- **`nl_margin_probe` (closes R3 `[UNVERIFIED]` item):** **`OK`**, `n_prompt=26, tok0=16, draft_len=3`, **`step1_argmax_match: true`**, **`dec_margin = bat_margin = 0.509678`**, **`top1_logit_abs_diff = 0.0`**, `dec_top5 == bat_top5` (`[13, 17.510921], [8, 17.001244], [11, 16.940441], [21, 16.374123], [17, 16.268936]`).
- **`dflash2_force` & `adaptive_auto` (`5/5` workloads each):** **`SESSION_CREATE_FAIL rc=1`** — **`"missing DFlash2 tensor: enc_output_norm.weight"`**. Real **probe/load mismatch bug**: `zwaan_spec_probe_capabilities` admitted `dflash2` without checking `enc_output_norm.weight`; because the harness passed `draft_path` to `adaptive_auto` once `dflash2` was admitted, `adaptive_auto` failed session creation too.
- **Matrix (`n_seq_max=1, max_new=32, repeats=3`, `active_k=4` for spec arms, `swap=0` all rows):**

| Workload | Arm | `rc=0` | Exact vs `native_off` | Committed `tok/s` mean (reps) | `native_base` mean | `acc/prop` (`rate`) | `draft ms` (reps) | `verify ms` (reps) | `rollback ms` (reps) | `total ms` (reps) | `fb/sw` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `code` | `native_off` | `3/3` | `3/3` | `8.47` (`2.09, 11.28, 12.04`) | `14.16` | `0/0` (`0.0%`) | `0.0, 0.0, 0.0` | `5629, 1850, 1728` | `0, 0, 0` | `15291, 2838, 2658` | `0/0` |
| `code` | `ngram_force` | `3/3` | `3/3` | `4.18` (`1.33, 4.88, 6.33`) | `15.52` | `5/21` (`23.8%`) | `0.0, 0.0, 0.0` | `4108, 3128, 2285` | `18108, 1575, 990` | `24029, 6561, 5055` | `0/0` |
| `code` | `native_mtp_force` | `3/3` | `3/3` | `4.91` (`4.05, 6.01, 4.68`) | `13.41` | **`15/15` (`100.0%`)** | `1524.8, 348.3, 704.7` | `3328, 1865, 2977` | `0, 0, 0` | `7907, 5321, 6833` | `0/0` |
| `repetitive_text` | `native_off` | `3/3` | `3/3` | `10.35` (`5.53, 12.27, 13.25`) | `14.41` | `0/0` (`0.0%`) | `0.0, 0.0, 0.0` | `3741, 2167, 1784` | `0, 0, 0` | `5787, 2607, 2415` | `0/0` |
| `repetitive_text` | `ngram_force` | `3/3` | `3/3` | `5.39` (`5.06, 4.96, 6.14`) | `14.92` | `0/22` (`0.0%`) | `0.0, 0.0, 0.0` | `3685, 3772, 2576` | `1215, 1234, 1209` | `6321, 6445, 5209` | `0/0` |
| `repetitive_text` | `native_mtp_force` | `3/3` | `3/3` | `5.14` (`4.47, 6.10, 4.84`) | `13.11` | **`14/16` (`87.5%`)** | `654.4, 342.0, 364.9` | `3463, 1880, 3213` | `364, 352, 363` | `7165, 5244, 6612` | `0/0` |
| `natural_language` | `native_off` | `3/3` | `3/3` | `10.35` (`4.59, 13.00, 13.47`) | `14.02` | `0/0` (`0.0%`) | `0.0, 0.0, 0.0` | `6021, 1859, 1769` | `0, 0, 0` | `6970, 2462, 2375` | `0/0` |
| `natural_language` | `ngram_force` | `3/3` | **`0/3`** | `6.42` (`4.67, 8.26, 6.31`) | `13.95` | `2/12` (`16.7%`) | `0.0, 0.0, 0.0` | `5121, 2202, 2931` | `676, 618, 1124` | `6846, 3873, 5070` | `0/0` |
| `natural_language` | `native_mtp_force` | `3/3` | **`0/3`** | `3.35` (`2.65, 3.98, 3.42`) | `11.88` | **`10/20` (`50.0%`)** | `1451.9, 433.1, 431.3` | `4975, 2417, 3727` | `2253, 1782, 1784` | `12078, 8046, 9370` | `0/0` |
| `reasoning` | `native_off` | `3/3` | `3/3` | `10.16` (`4.73, 12.49, 13.27`) | `14.64` | `0/0` (`0.0%`) | `0.0, 0.0, 0.0` | `3952, 1851, 1744` | `0, 0, 0` | `6768, 2563, 2411` | `0/0` |
| `reasoning` | `ngram_force` | `3/3` | `3/3` | `6.37` (`5.35, 6.74, 7.02`) | `15.44` | `2/20` (`10.0%`) | `0.0, 0.1, 0.0` | `3459, 2438, 2282` | `1143, 939, 910` | `5986, 4745, 4560` | `0/0` |
| `reasoning` | `native_mtp_force` | `3/3` | `3/3` | `4.50` (`4.13, 4.22, 5.14`) | `13.22` | **`13/17` (`76.5%`)** | `465.2, 371.6, 366.1` | `3563, 3387, 2100` | `697, 705, 704` | `7751, 7577, 6228` | `0/0` |
| `editing` | `native_off` | `3/3` | `3/3` | `10.46` (`5.64, 12.65, 13.07`) | `15.09` | `0/0` (`0.0%`) | `0.0, 0.0, 0.0` | `3630, 1806, 1735` | `0, 0, 0` | `5673, 2529, 2447` | `0/0` |
| `editing` | `ngram_force` | `3/3` | **`0/3`** | `6.14` (`5.53, 6.08, 6.80`) | `15.48` | `6/24` (`25.0%`) | `0.0, 0.0, 0.0` | `2782, 2292, 2265` | `1447, 902, 895` | `5785, 5260, 4703` | `0/0` |
| `editing` | `native_mtp_force` | `3/3` | **`0/3`** | `4.83` (`4.27, 5.68, 4.54`) | `13.55` | **`14/16` (`87.5%`)** | `586.0, 345.0, 349.8` | `3604, 1961, 2992` | `351, 352, 361` | `7488, 5630, 7047` | `0/0` |

*(Raw microsecond `draft_us` for `ngram_force` is `28–64 us`, rounded to `0.0–0.1 ms` above; exact values in `phase_d_spec_rows.jsonl`.)*

## Concrete Bugs & Findings for Engine Follow-Up

1. **`dflash2` probe/load mismatch:** `zwaan_spec_probe_capabilities` admits `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` as `admitted=true`, but `zwaan_spec_session_create` fails `rc=1` with `"missing DFlash2 tensor: enc_output_norm.weight"`. This also caused `adaptive_auto` to fail when given that companion path.
2. **Deterministic speculative token divergence (all arms self-consistent across 3 reps):**
   - `natural_language`: `nl_margin_probe` step-1 `eval_decode(1)` vs `eval_batch(4)` matched **bit-exact** (`13: 17.510921`, `margin=0.509678`, `diff=0.0`), yet `ngram_force` diverged at `idx=1` (`ref=13` vs `got=15`) and `native_mtp_force` diverged at `idx=16` (`ref=15339` vs `got=1902`).
   - `editing`: `ngram_force` diverged at `idx=27` (`ref=198` vs `got=271`) and `native_mtp_force` diverged at `idx=31` (`ref=1992` vs `got=26532`).
3. **Real `blk.40` `NativeMtpDrafter` works end-to-end (`15/15 rc=0`, zero crash/OOM/swap, `50.0%–100.0%` acceptance) but is net slower than native (`3.35–5.14` vs warm `native_off` `11.28–13.47 tok/s`):** even on `code` (`15/15` accepted, `0` rollbacks), `total_ms` is `5321–7907 ms` vs `verify` `1865–3328 ms` + `draft` `348–1525 ms` (~`3.1 s` unaccounted session/prefill/tap overhead). `ngram_force` is also slower than native (`4.18–6.42 tok/s`) due to rollback cost (`618–18108 ms`).

## Artifacts

- `phase_d_spec_result.json` | `phase_d_spec_rows.jsonl` (`58` lines) | `cu_accounting.json` | `host_outcome.json` | `closure_done.json` | `closure_hb.json` | `hw_fingerprint.json` | `build_fingerprints.json` | `c0_result.json` | `src_meta.json` | `phase_d_spec.log` | `worker.log` | `spec_2c_stderr.log` | `SUMMARY.md`
