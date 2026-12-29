# Z10-Final #32: Lossless vs Lossy KV Packing Evaluation

- **Status:** Measured synthetic CPU evaluation (`NO-GO` for hot-path custom lossless RLE/byte-plane packing; keep `Q4_0` KV experimental / off-default).
- **Harness:** [`tests/cpp/test_zwaan_kv_codec_eval.cpp`](../../tests/cpp/test_zwaan_kv_codec_eval.cpp) (`test_zwaan_kv_codec_eval: pass=24 fail=0`).
- **Base commit:** `503111203cd29c15003756ecbd83c0dfcbe5608b` (unmodified `ggml-base` CPU substrate, Release build, zero new dependencies, single-pass 16 MiB slabs).
- **Scope:** Local synthetic `16 MiB` F16 KV slabs (`8,388,608` elements) and `16`-token page restore latency (`16 * 4 * 128` elements = `16,384 B`, averaged over 256 restores). Not a real-model perplexity/attention benchmark (heavy GPU/CPU perf runs suspended pending cooling maintenance).

## Measured Results

| Workload | Codec | Ratio (`orig/packed`) | Enc (GB/s) | Dec (GB/s) | Bit-exact | Cosine | Max Abs Err | 16-tok Page Restore (`us`) | Packed Page (B) |
|---|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| `f16_smooth_16m` | `lossless_rle` | `0.993x` | `1.30` | `8.23` | yes | `1.000000` | `0.000e+00` | — | — |
| `f16_smooth_16m` | `lossless_bp_rle` | `1.094x` | `0.51` | `1.43` | yes | `1.000000` | `0.000e+00` | — | — |
| `f16_smooth_16m` | `lossless_bpxor_rle` | `1.041x` | `0.56` | `1.52` | yes | `1.000000` | `0.000e+00` | `6.33` | `15733` |
| `f16_smooth_16m` | `lossy_q8_0` | `1.882x` | `0.49` | `5.02` | no | `0.999995` | `1.846e-03` | `1.14` | `8704` |
| `f16_smooth_16m` | `lossy_q4_0` | `3.556x` | `1.04` | `6.35` | no | `0.998624` | `2.824e-02` | `1.28` | `4608` |
| `f16_sparse_16m` | `lossless_rle` | `1.404x` | `0.36` | `1.12` | yes | `1.000000` | `0.000e+00` | — | — |
| `f16_sparse_16m` | `lossless_bp_rle` | `1.150x` | `0.25` | `0.73` | yes | `1.000000` | `0.000e+00` | — | — |
| `f16_sparse_16m` | `lossless_bpxor_rle` | `1.086x` | `0.24` | `0.88` | yes | `1.000000` | `0.000e+00` | `8.61` | `15161` |
| `f16_sparse_16m` | `lossy_q8_0` | `1.882x` | `0.23` | `5.02` | no | `0.999975` | `5.128e-02` | `1.12` | `8704` |
| `f16_sparse_16m` | `lossy_q4_0` | `3.556x` | `1.14` | `6.60` | no | `0.994207` | `9.092e-01` | `1.21` | `4608` |
| `f16_gauss_16m` | `lossless_rle` | `0.992x` | `1.39` | `8.88` | yes | `1.000000` | `0.000e+00` | — | — |
| `f16_gauss_16m` | `lossless_bp_rle` | `0.993x` | `1.01` | `4.61` | yes | `1.000000` | `0.000e+00` | — | — |
| `f16_gauss_16m` | `lossless_bpxor_rle` | `0.992x` | `0.92` | `2.59` | yes | `1.000000` | `0.000e+00` | `4.27` | `16509` |
| `f16_gauss_16m` | `lossy_q8_0` | `1.882x` | `0.52` | `5.06` | no | `0.999986` | `2.166e-02` | `2.32` | `8704` |
| `f16_gauss_16m` | `lossy_q4_0` | `3.556x` | `0.78` | `3.34` | no | `0.996313` | `4.868e-01` | `1.28` | `4608` |

## Real-Model CPU KV Dump (`SmolLM2-135M-Instruct-Q4_0.gguf`, Wave A2)

Executed via `test_zwaan_kv_codec_eval --real-kv SmolLM2-135M-Instruct-Q4_0.gguf 16 2` (`pass=5 fail=0`, CPU-only, 2 threads, `kv=f16`, unmodified `ggml-base` `1579b02`):
- `REAL_KV_META`: `layers=30`, `prompt_toks=16`, `bytes=368640`, `elems=184320`, **`exact_zero_pct=0.000%`**, `rle_max_write_amp=1.0078`.

| Real KV Codec | Ratio (`orig/packed`) | Write Amp (`packed/orig`) | Enc (GB/s) | Dec (GB/s) | Exact / Cosine | Max Abs Err |
|---|---:|---:|---:|---:|---:|---:|
| `lossless_rle` | `0.992x` | `1.0078` | `0.64` | `5.81` | bit-exact (`1`) | `0.000e+00` |
| `lossless_bp_rle` | `0.992x` | `1.0076` | `0.73` | `8.80` | bit-exact (`1`) | `0.000e+00` |
| `lossless_bpxor_rle` | `0.992x` | `1.0076` | `0.86` | `2.76` | bit-exact (`1`) | `0.000e+00` |
| `lossy_q8_0` | `1.882x` | `0.5312` | `0.44` | `8.35` | `cos=0.999970` | `6.738e-02` |
| `lossy_q4_0` | `3.556x` | `0.2812` | `1.07` | `12.71` | `cos=0.992400` | `1.071e+00` |

Real transformer `F16` KV slabs contain `0.000%` exact zeros, confirming lossless RLE/byte-plane/XOR slightly **expands** real KV data (`+0.76%` to `+0.78%` write amplification) while `Q4_0` reaches `max_err=1.071`. (Note: Zstd/LZ4 entropy coding on larger multi-model real KV dumps remains optional if cold host-spill ever becomes justified.)

## Decision (`GO / NO-GO`)

1. **Custom lossless byte-plane / XOR-delta RLE on the KV hot path — `NO-GO`.**
   - Realistic smooth activations gain only `1.041x–1.094x` (Gaussian negative control expands slightly to `0.992x–0.993x`).
   - Single-page (`16 KiB`) decode takes `4.27–8.61 us` (`3.7x–7.7x` slower than `Q8_0` dequant) and requires an extra staging buffer.
   - Only sparse zero-heavy slabs (`60%` zeros) reach `1.404x` with raw RLE; that could only matter as a cold host-spill option if real-model KV dumps show high exact-zero sparsity.
2. **Explicit opt-in `Q8_0` KV — `GO (existing policy-gated opt-in)`.**
   - Fixed `1.882x` compression, `5.02–5.06 GB/s` decode, `1.12–2.32 us` per 16-token page, and cosine `>=0.999975` across all three distributions.
3. **`Q4_0` KV — `KEEP EXPERIMENTAL / OFF-DEFAULT`.**
   - Fixed `3.556x` compression, but outlier/masked activations show `cos=0.994207` and `max_err=9.092e-01` (versus `5.128e-02` for `Q8_0`). No silent promotion; requires explicit user opt-in and real-model perplexity gating.

## Asymmetric KV Quantization & `Q5_0` Probe (`#37` / `Z10B-35`, Wave 1.4)

Executed via `test_zwaan_kv_codec_eval --asym-kv <gguf> 24 8 2` (`pass=8 fail=0` per model, CPU-only, 2 threads, `flash_attn=true`, unmodified GGML `1579b02`, natural English prompt tokenized via `ZwaanTokenizer`, `F16/F16` default unchanged).
- **Direct GGML `1579b02` `Q5_0` micro-probe (`set_rows` + `mul_mat` + `flash_attn_ext`):** `q50_q50(fa_cos=0.999172, mm_cos=0.998591)`, `q80_q50(fa_cos=0.999147, mm_cos=0.999970)` — clean, so `ZWAAN_KV_DTYPE_Q5_0` is enabled strictly as **experimental opt-in** in `map_kv_dtype` / `is_supported_kv_dtype` (`F16` stays default).

| Model | `K / V` Dtype | KV Bytes (incl. rot) | Buf Ratio | Row Ratio | Logits Cosine | Max Abs Err | Greedy Match | Prompt PPL | Delta PPL |
|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| `SmolLM2-135M-Instruct-Q4_0` | `f16 / f16` | `5,898,240` | `1.000x` | `1.000x` | `1.000000` | `0.000e+00` | `8/8` | `7.5987` | `+0.0000` |
| `SmolLM2-135M-Instruct-Q4_0` | `q8_0 / q8_0` | `3,149,824` | `1.873x` | `1.882x` | `0.999597` | `7.326e-01` | `8/8` | `7.4804` | `-0.1184` |
| `SmolLM2-135M-Instruct-Q4_0` | `q8_0 / q5_0` | `2,596,864` | `2.271x` | `2.286x` | `0.999614` | `7.527e-01` | `8/8` | `7.4049` | `-0.1938` |
| `SmolLM2-135M-Instruct-Q4_0` | `q8_0 / q4_0` | `2,412,544` | `2.445x` | `2.462x` | `0.999207` | `9.949e-01` | `8/8` | `7.4163` | `-0.1825` |
| `Qwen3-0.6B-Q4_0` | `f16 / f16` | `29,360,128` | `1.000x` | `1.000x` | `1.000000` | `0.000e+00` | `8/8` | `11.4521` | `+0.0000` |
| `Qwen3-0.6B-Q4_0` | `q8_0 / q8_0` | `15,679,488` | `1.873x` | `1.882x` | `0.998964` | `6.194e-01` | `3/8` | `11.7471` | `+0.2950` |
| `Qwen3-0.6B-Q4_0` | `q8_0 / q5_0` | `12,926,976` | `2.271x` | `2.286x` | `0.998666` | `7.289e-01` | `3/8` | `11.8786` | `+0.4265` |
| `Qwen3-0.6B-Q4_0` | `q8_0 / q4_0` | `12,009,472` | `2.445x` | `2.462x` | `0.997314` | `9.854e-01` | `3/8` | `12.1039` | `+0.6518` |

On `Qwen3-0.6B`, `K=Q8_0/V=Q5_0` (`2.286x` row ratio, `cos=0.998666`, `dppl=+0.4265`) lands cleanly between `Q8_0/Q8_0` (`1.882x`, `dppl=+0.2950`) and `Q8_0/Q4_0` (`2.462x`, `cos=0.997314`, `dppl=+0.6518`), with `SmolLM2-135M` holding `8/8` greedy parity across all pairs. Both `Q5_0` and `Q4_0` remain **experimental / opt-in only**; `F16/F16` stays default. (Long-context multi-hundred-token GPU PPL remains optional Colab validation.)
