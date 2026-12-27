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
- F1 start balance: `3821.80 CU` -> final balance: **`3820.62 CU`** (total F1 delta: **`1.18 CU`**; matched C0–C5 run `task-206` cost **`0.42 CU`**).
- Verified post-run via `colab sessions` + `colab usage`: **`session_terminated: true`**, `No active sessions found on server`, `Usage rate: 0.00/hr`, `Active assignments: 0`.
