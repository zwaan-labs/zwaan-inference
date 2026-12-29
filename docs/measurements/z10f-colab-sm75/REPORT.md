# Z10-Final Independent Colab Tesla T4 (SM75) Validation Report

> **Environment classification:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`).
> **Never merge or label these numbers as RTX 3050 Ti SM86 results.**
> Historical `docs/measurements/**` remain untouched; prior 8-vCPU `cu13` `source_build_sm75` C0/C1 artifacts are preserved verbatim under [`preserved-c0-c1/`](preserved-c0-c1/).

## 1. Provenance & Hardware Fingerprint

- **Orchestrator / worker commit:** `b726d195dacc2bea388c0e706f9e1830f26cdc56` (`sprint/z10f-colab`)
- **Engine tree SHA:** `e8d1bfdf6bc938f47047120db32424a07d03a019` (byte-identical to `e5c3b3f97e4716f85dccf45314a1054b13dc6be1`)
- **Baseline SHA (C5 A/B/A):** `b9894d9c72d5bb536492a3b91015d87205f4bf1c`
- **GGML substrate:** unmodified upstream `1579b02545274244eb159d204218d8dfab37baf0` (`ggml_patched: false`)
  - **CPU backend:** built from source (`avx2/fma/f16c/avx512=ON`, `libggml-base.so` SHA-256 `824af1f3...`)
  - **CUDA backend (Tier-1 wheel reuse, `libzwaan_*` excluded):** `libggml-cuda.so` extracted from `zwaan_inference_cuda-0.1.0b5-py3-none-manylinux_2_28_x86_64.whl` (SHA-256 `cf0563d4448ac7a2cb236608ce244df476db074ae33eedc844f8deefc2764257`) with isolated `nvidia-cuda-runtime-cu12` + `nvidia-cublas-cu12` runtime libs (`cuobjdump` SM75 + `ldd` clean; zero system CUDA edits).
- **VM fingerprint ([`matched-c0-c5/hw_fingerprint.json`](matched-c0-c5/hw_fingerprint.json)):**
  - GPU: `Tesla T4`, CC `7.5`, VRAM `15360 MiB` (`14913 MiB` free), driver `580.82.07`, power limit `70 W`
  - CPU: `Intel(R) Xeon(R) CPU @ 2.00GHz` (`8` logical / `4` physical cores, `avx2/fma/f16c/avx512f/bw/vl`, `avx512vnni=false`)
  - RAM: `52214 MiB` total (`50731.3 MiB` free), Swap `0 MiB`, Disk free `235.57 GiB`
  - Toolchain: `nvcc` `13.0.88`, `g++ 13.3.0`, `Linux-6.6.159+-x86_64-with-glibc2.39`
- **Model revisions & SHA-256 ([`matched-c0-c5/models_meta.json`](matched-c0-c5/models_meta.json)):**
  - `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db...`: `q4_0` (`7671c0c304e6ce5a...`), `q4_k_m` (`74a4da8c9fdbcd15...`)
  - `unsloth/Qwen3.5-0.8B-GGUF` @ `6ab461498e20`: `Q4_0` (`444406ddd926550c...`)
  - `unsloth/gemma-3-270m-it-GGUF` @ `c90975dbd40c`: `Q4_0` (`e479ea2962bdcdc7...`)
  - `allenai/OLMoE-1B-7B-0924-Instruct-GGUF` @ `02ab6ea6894a`: `Q4_0` (`361e8d83f0820e50...`)

## 2. Stage Summary (`matched-c0-c5/`, single VM, zero HW mixing)

| Stage | Status | Key Evidence |
|---|---|---|
| **C0** | **`PASS`** | `47/47` `zwaan_*` exports, zero `libllama`/`libgomp`, PCIe `H2D=12.37 GB/s`, `D2H=13.16 GB/s`, full `build_fingerprints.json` |
| **C1** | **`PASS`** | `9/9` C++ suites PASS (`d04_d10 40/0`, `kernels 64/0`, `paged_kv 297/0`*, `z9_mgpu 142/0`, `repack_loader`, `repack_rollback`, `expert_cache`, `c99_abi`, `z8_format_quant`); `D04_BENCH N=8`: raw `0.5006 ms` / `cpu_repack=0.2323 ms` / `zwaan_q40_avx512_bw_dq_vl=0.1472 ms` |
| **C2** | **`PASS`** | `4/4` real models OK on T4 GPU & Xeon CPU (exact token match: `qwen25_q40`, `qwen35_q40`; FP rounding diff: `gemma3_q40`, `olmoe_q40`) |
| **C3** | **`PASS`** | Real OLMoE `Q4_0` `ZwaanBlockQ4_0x8` (`48` tensors repacked, `skip=none`, `swap_delta=0`): no-EC `+70.5% dec / +68.1% pp` (`tok_exact=False`); EC256 `+44.3% dec / +69.3% pp` (`tok_exact=True`); D-11 Exp A–D all `PASS`, `swap_delta=0.0 MiB` (`#8` multi-GPU `HARDWARE_BLOCKED`) |
| **C4** | **`PASS`** | `BENNY-9.3` 4-way + Fair-RR/Meta-Ctrl (`EC=256`, `repack=native`, `swap_delta=0` on all 15 runs); `#39` context scaling `5/5 OK` `2K..64K` (`c65536`: `295.24 dec / 12568.1 pp tok/s`, `kv=768 MiB`, `vram_delta=1198 MiB`) |
| **C5** | **`PARTIAL`** | `4/6` cells `PASS`, `2/6` honest `REJECT` (details below) |

*\*`test_zwaan_z72_paged_kv` printed `[WARN] CPU backend unavailable; skipping SWA FA parity` while passing `297/0`.*

## 3. Key Quantitative Highlights

### C2 — Real-Model SM75 Compatibility & GPU/CPU Parity
| Model | GPU dec / pp (tok/s) | CPU dec / pp (tok/s) | GPU VRAM delta | Exact tokens (GPU == CPU) |
|---|---:|---:|---:|---|
| `qwen25_q40` | `276.24` / `7648.08` | `54.56` / `122.97` | `378 MiB` | `True` (`3e7f56a38db24395`) |
| `qwen35_q40` | `182.35` / `5155.76` | `13.54` / `83.36` | `558 MiB` | `True` (`6c392ed2634b48b1`) |
| `gemma3_q40` | `315.28` / `8157.13` | `79.13` / `367.16` | `266 MiB` | `False` (`7dce914f...` vs `21454b6a...`) |
| `olmoe_q40` | `209.14` / `2568.55` | `24.09` / `43.43` | `3896 MiB` | `False` (`f36b509e...` vs `13ed1fd5...`) |

### C3 — Real OLMoE-1B-7B `Q4_0` D-04 & D-11 Exp C (`EC=256`, `swap_delta=0.0 MiB`)
- **Direct D-04 (no-EC):** `off` `29.69 dec / 81.28 pp` (`76a9c537e696ffaf`) vs `native` **`50.62 dec / 136.60 pp`** (`d1a5cacdb3ff5b45`, `repack_native_q40_tensors=48`). Note `native` matches both `ec256_off` and `ec256_native` (`d1a5cacdb3ff5b45`), diverging from no-EC `off` at token index `1` (`61` vs `85`).
- **Direct D-04 (`EC=256` LFU):** `off` `53.48 dec / 79.08 pp` vs `native` **`77.16 dec / 133.86 pp`** (`exact=True`, `d1a5cacdb3ff5b45`).
- **D-11 Exp C (`EC=256`, 4 arms, all `OK`, `swap_d=0.0`):** `repack_native_d04` **`73.10 tok/s`** (`hit=0.647`, `48` tensors) > `repack_off` `65.89` (`hit=0.650`) > `default` `61.89` (`hit=0.650`) > `repack_ggml` `47.55` (`hit=0.368`).
- **D-11 Exp A/B/D:** `A=PASS`, `B=PASS`, `D=PASS` (`7/7` runnable transitions OK incl. tiny-VRAM fail-closed rejection + recovery and cancel + recovery; `#8` multi-GPU `HARDWARE_BLOCKED`).
- **`pr33386` removal gate note:** Although native `Q4_0x8` beat unmodified GGML repack in Exp C on SM75/AVX-512, keep `pr33386` **`INTERIM_RETAINED`** until re-verified against the Phase 3 integrated commit containing `native-exec` `3ec0600` (and until the token-1 tie between no-EC `off` vs `native`/`ec256` is reconciled if exact no-EC parity is required).

### C4 — BENNY-9.3 (`EC=256`, `repack=native`) & Context Scaling
- `domain_profile_plus_adaptive`: in `81.25 tok/s` (`hit=0.664`), out `62.62 tok/s` (`hit=0.528`)
- `frozen_domain_profile`: in `66.75` (`hit=0.554`), out `47.67` (`hit=0.253`)
- `static_pinning`: in `59.22` (`hit=0.250`), out `54.63` (`hit=0.250`)
- `adaptive_caching`: in `58.00` (`hit=0.435`), out `53.43` (`hit=0.362`)
- `adaptive_fair_rr_off` -> `adaptive_fair_rr_on`: hit rate `0.266 -> 0.435` (`+16.9 pp` in-domain), `0.244 -> 0.362` (`+11.8 pp` OOD)
- `adaptive_meta_ctrl_on`: in `59.85` (`hit=0.435`), out `52.43` (`hit=0.362`, `ec_meta_ctrl=1`)
- `#39` `qwen25_q40` GPU `f16` KV scaling (`2K..64K`): `c2048=274.93`, `c8192=296.16`, `c16384=298.47`, `c32768=293.94`, `c65536=295.24 tok/s` (identical SHA `0870c9bb86b27c54` across `8K/16K/32K/64K`).

### C5 — Matched `b9894d9c` Baseline vs Candidate A/B/A (`PARTIAL`)
| Cell | Verdict | `Δ dec` | `Δ pp` | `Δ RSS / VRAM` (MiB) | Exact? | Notes |
|---|---|---:|---:|---|---|---|
| `qwen25_05b_gpu` | **`PASS`** | `-0.608%` | `-1.725%` | `+0.09 / 0.0` | `True` | `A1/B1/A2 = 320.5/317.6/318.6` |
| `qwen35_08b_gpu` | **`PASS`** | `+0.062%` | `-0.529%` | `+0.11 / 0.0` | `True` | `182.6/181.9/181.0` |
| `olmoe_q40_gpu` | **`PASS`** | `+0.809%` | `-0.920%` | `-0.06 / 0.0` | `True` | `204.8/204.7/201.4` |
| `olmoe_q40_moecpu_lfu_256` | **`PASS`** | **`+37.558%`** | `+0.827%` | `+0.49 / 0.0` | `True` | Fair-RR ON vs `b9894d9c` (`43.4/61.2/45.6`) |
| `olmoe_q40_moecpu_default` | `REJECT` | `+5.758%` | `-4.377%` | `+0.31 / 0.0` | `True` | Single-trial `pp` jitter `< -3.00%` (`84.0/79.1/81.5`) |
| `olmoe_q40_moecpu_d04_vs_base` | `REJECT` | **`+51.669%`** | **`+60.162%`** | `+48.86 / 0.0` | `False` | `76a9c537...` vs `d1a5cacd...` (matches `ec256_off`/`ec256_native`) |

## 4. Compute-Unit Accounting & Session Teardown

- See [`cu_accounting.json`](cu_accounting.json).
- F1 start balance: `3821.80 CU` -> final balance (after Section 5 integrated rerun): **`3820.18 CU`** (total F1 delta: **`1.62 CU`**; `task-206` cost `0.42 CU`, `task-270` cost `0.44 CU`).
- Verified post-run via `colab sessions` + `colab usage`: **`session_terminated: true`**, `No active sessions found on server`, `Usage rate: 0.00/hr`, `Active assignments: 0`.

## 5. Integrated `7b1bb91` SM75 Rerun (`integrated-rerun/`, separate single VM)

- **Commit / Engine tree:** `5457da80fbba54805d412ef4c0aefaea84059e82` (`engine` tree `aab2ee272a139e74f52be756fda66362150f21e1`, identical to `7b1bb91`, containing `arch-dense` `a1f804a`, `native-exec` `0e3a4e3`, `arch-hybrid` `51b5126`).
- **HW / Substrate:** Identical `Tesla T4` SM75, `8` vCPU AVX-512, `52214 MiB` RAM, driver `580.82.07`, `nvcc 13.0.88`, Tier-1 `0.1.0b5` `libggml-cuda.so` (`sha256: cf0563d4...`) + isolated `cu12` runtime libs (`0.44 CU`, `session_terminated: true`, `0` active).
- **Stage results:**
  - **`C0`: `PASS`** (`47/47` `zwaan_*`, `zero_libllama_libgomp: true`).
  - **`C1`: `PASS` (`16/16` suites on SM75)** — all 9 original suites plus all 7 new Z10-Final suites: `test_zwaan_arch_dense_moe_expanded` (`793/0`, 49 arch configs), `test_zwaan_arch_hybrid_ssm` (`225/0`), `test_zwaan_hybrid_e2e` (`208/0`), `test_zwaan_arch_encoder_embed` (`40/0`), `test_zwaan_z10f_adaptive_serving` (`35/0`), `test_zwaan_z4_architectures` (`rc=0`), `test_zwaan_z4_hybrid` (`rc=0`); `D04_BENCH N=8`: `raw=0.5964 / cpu_repack=0.3676 / zwaan_q40_avx512_bw_dq_vl=0.2754 ms`.
  - **`C2`: `PASS`** (`4/4` real models OK: `qwen25_q40` `310.91/50.25` exact=`True`, `qwen35_q40` `176.31/13.24` exact=`True`, `gemma3_q40` `290.72/83.57` exact=`False`, `olmoe_q40` `186.32/22.74` exact=`False`).
  - **`C3`: `PASS`** (`repack=48`, `skip=none`, `swap_delta=0.0 MiB`):
    - No-EC: `off` `31.51 dec / 77.92 pp` vs `native` **`45.15 dec / 126.64 pp`** (`+43.3% / +62.5%`).
    - Token-1 diff check (`no_ec_first_diff_pos=1`, **`native_matches_ec256_off=True`**): `off` = `[272, 85, 621, 61, 1669, 1766, 1863, 1095]` (`76a9c537e696ffaf`); `native`, `ec256_off`, and `ec256_native` ALL emit `[272, 61, 1669, 1766, 1863, 1095, 83, 546]` (`d1a5cacdb3ff5b45`). (`z5_native_bench` does not dump raw top-2 logits, so logit margin is `NOT_MEASURED`; `pr33386` stays **`INTERIM_RETAINED`** because native `Q4_K` repack was not added.)
    - `EC=256`: `off` `56.78 / 79.19` vs `native` **`66.82 / 128.15`** (`exact_ec256=True`).
    - D-11 Exp A–D: all **`PASS`**, `swap_d=0.0` (Exp C: `native_d04=70.77` > `off=56.70` > `default=50.63` > `ggml=41.23 tok/s`).
  - **`C5`: `PARTIAL` (`5/6 PASS`, `1/6 REJECT` — actual `c5_result.json` status; note `outcome.json` recorded `PASS` only because `poll_worker` exited on `alive=False` before downloading `C5_done.json`):**
    - `qwen25_05b_gpu`: **`PASS`** (`dec -0.24%`, `pp -0.26%`, `rss +0.15`, `vram 0.0`, exact=`True`)
    - `qwen35_08b_gpu`: **`PASS`** (`dec -0.01%`, `pp -1.70%`, `rss +0.60`, `vram 0.0`, exact=`True`)
    - `olmoe_q40_gpu`: **`PASS`** (`dec -0.63%`, `pp +0.81%`, `rss +0.34`, `vram 0.0`, exact=`True`)
    - `olmoe_q40_moecpu_default`: **`PASS`** (`dec +2.29%`, `pp -0.73%`, `rss +0.41`, `vram 0.0`, exact=`True` — earlier `-4.38%` was single-trial jitter)
    - `olmoe_q40_moecpu_lfu_256`: **`PASS`** (**`dec +36.20%`**, `pp +2.31%`, `rss -0.02`, `vram 0.0`, exact=`True`)
    - `olmoe_q40_moecpu_d04_vs_base`: **`REJECT`** (**`dec +50.24%`**, **`pp +59.84%`**, `rss +49.86 MiB`, exact=`False`: `76a9c537...` vs `d1a5cacd...`)

## 6. Closure Validation on `5031112` Engine Tree (`closure-validation/`)

- See [`closure-validation/REPORT.md`](closure-validation/REPORT.md) (`engine` tree `9b0d2f13`, two matched 8-vCPU T4 SM75 VMs: `check_hw_compatibility = ([], [])`, `1.32 CU` total, `3818.86 CU` final balance, `session_terminated: true`, `0` active).
- **Part A (`34/34` un-gated HF checkpoints, `32` archs):** **`29/34 OK`** (`18/29` exact GPU==CPU, `11/29` divergent), **`5/34 FAIL`** (`openelm` `GGML_ASSERT(ggml_can_mul_mat(k, q))`, `falcon_h1`/`rwkv6`/`rwkv7` missing `blk.0.ffn_norm.weight`, `plamo2` missing `blk.0.ssm_dt_norm.weight`).
- **Part B (`olmoe_q40` `--dump-logits-topk 5`):** **Resolved as expected near-tie (`margin=0.0301` at step 1 between `85` and `61` in `no_ec_off`, flipping to `61` across `no_ec_native` / `ec256_off` / `ec256_native`).**
- **Part C (D-04 `Q4_0` + `Q4_K` + `pr33386`):** `olmoe_q40` `native Q4_0x8` wins decisively (`48.64`/`55.04` dec vs `pr33386` `41.44`/`45.18` vs `ggml` `38.74`/`42.32` vs `off` `32.36`/`45.85`); `olmoe_q4km` `native Q4_Kx8` (`40` tensors) is **100% bit-exact** (`77e4d280e5e8412f`) across all 4 arms but slower (`31.82`/`30.17` dec vs `off` `38.59`/`39.07`); `ggml_repack == pr33386` bit-identically on 6/6 cells.
- **CU accounting note:** Section 4 above reflects the balance after Section 5 (`3820.18 CU`); after Section 6 closure, final balance is **`3818.86 CU`** (cumulative F1 delta **`2.94 CU`**, see [`cu_accounting.json`](cu_accounting.json)).
