# Zwaan Inference — Z8.2 Format, Quantization & Conversion Contract

> **Version:** `1.1` (`2026-12-26`, post-Z8 Wave 1+3 empirical probe & `Q4_0` KV measurements)
> **Pinned GGML Substrate:** `1579b02545274244eb159d204218d8dfab37baf0` (`ggml.h`, `ggml-common.h`; Z8 added zero GGML patches — note pre-existing interim CI `engine/patches/ggml-cpu-q40-repack-pr33386.patch` remains `INTERIM_RETAINED` under `D-04`/`Z10B-40`)
> **Related Issues:** `#32` (packed KV research), `#37` (ternary/BitNet, tokenizer/template gates, `Q4_0` KV quality), `#53` (MXFP4 type 39), `#68` (`f16` KV default), `#96` (policy-gated `Q8_0` KV candidacy)
> **Companion Doc:** [`z8-capability-matrix.md`](z8-capability-matrix.md)

## 1. Non-Negotiable Contract Invariants

1. **GGUF + GGML primary:** Zwaan loads GGUF natively via `libggml-base` with **zero** `libllama` and **zero** silent conversion layers.
2. **Strict dtype separation:** **Weight quantization**, **KV cache quantization**, and **compute/accumulation dtype** are three independent contracts and must never be conflated.
3. **Anti-amplification fail-closed policy:** An unsupported or unverified weight or KV dtype **must fail closed** with an explicit error naming the tensor, dtype, and backend. Zwaan **never** silently dequantizes unsupported tensors into `F16`/`F32` RAM or VRAM buffers.
4. **No implicit lossy LM-head requantization (`REJECTED`):** Runtime/automatic lossy requantization of `output.weight` (`int4`/`int8`) is explicitly **REJECTED** (see §7).
5. **No fake verification:** Types merely present in `ggml.h` (`enum ggml_type`) are **NOT** advertised as supported until empirically probed and numerically verified on the target backend.

## 2. GGUF Format Versions, Sharding & Loader Safety

Grounded in `engine/src/zwaan_gguf_loader.cpp` (`966L` — watchlist for split into `zwaan_gguf_shards.cpp`) and `engine/src/zwaan_gguf_kv.cpp` (`410L`):

| Feature | Current State (`6c909ff7`) | Contract Requirement |
| --- | --- | --- |
| **GGUF v1** | **Rejected** (`zwaan_gguf_loader.cpp:169`: `version != 2u && version != 3u`) | Remain fail-closed unless an explicit legacy-checkpoint requirement justifies v1 32-bit count/string parsing; never guess v1 layout. |
| **GGUF v2** | **Accepted** (`version == 2u`, 64-bit counts/strings) | Supported with bounded pre-flight header checks (`raw_n_tensors <= max_tensors`, `raw_n_kv <= max_kv_entries`, `max_header_bytes`). |
| **GGUF v3** | **Accepted** (`version == 3u`; all `18/18` local files are v3) | Primary format. |
| **Sharding (`split.*`)** | **Verified real-model** (`Qwen4-35B-A3B`: 3 shards, `T=0+118+764=882`) | Canonical `<prefix>-00001-of-0000N.gguf` discovery (`zwaan_gguf_loader.cpp:392-451`); reject mismatched `split.count`, non-zero primary `split.no`, missing siblings, mismatched `general.architecture`, duplicate tensor names across shards, and merged count `!= split.tensors.count`. |
| **Bounds & overflow** | Enforced (`zwaan_gguf_loader.cpp:208-330`) | Power-of-two `alignment <= max_alignment`, `data_offset` alignment, checked 64-bit mul/add for `n_elems`/`row_bytes`/`nbytes`/`rel_end`/`abs_off`, `gguf_get_tensor_size() == nbytes`, monotonic non-overlapping offsets, `rel_off + nbytes <= data_section_avail`. |
| **Identity digests** | Enforced (`4081a82`, no-RSS `pread_exact`) | Full SHA-256 (`verified_model_sha256`) only for unreplaced `<= 64 MiB` files or explicit full hash; larger models emit `sampled-fp-v1:<hex>` + per-instance `instance_scoped_id` (disables unsafe cross-instance cache reuse). Live `(dev, ino, size, mtime)` checked on lookup. |
| **Type-safe KV access** | Enforced (`zwaan_gguf_kv.cpp:15-159`) | Check `gguf_get_kv_type()` before every `gguf_get_val_*` (zero `GGML_ABORT`); bounded array lengths (`<= 1M` scalars, `<= 2M` strings). |
| **Tied embeddings** | Supported (`output.weight` absent -> reuse `token_embd.weight`) | Verified on 6 local real models (`gemma-4-26B`, `gemma-4-E4B`, `Qwen3-0.6B`, `Qwen3.5-0.8B`, `SmolLM2-135M`, `gemma-3-270m`). Validator must confirm `token_embd.weight` dtype is compatible with matmul/LM-head backend. |
| **Malformed/corrupt inputs** | Fail-closed (`LoaderErrorCode`) | Return typed errors (`InvalidMagicOrVersion`, `TruncatedFile`, `HeaderLimitExceeded`, `InvalidAlignment`, `InvalidDimensions`, `InvalidTensorOffset`, `OutOfBoundsLayout`, `IntegerOverflow`, `DuplicateTensor`, `MissingShard`, `InconsistentShardMetadata`, `UnsupportedQuantization`). Zero crashes or `GGML_ABORT`. |

## 3. Weight Quantization Matrix (`ggml.h` @ `1579b02`)

Block sizes (`QK`) and bytes match `ggml-common.h` (`1579b02`). Across the 18 files in `models_inventory.json`, `13` dtypes appear on disk (`BF16, F16, F32, IQ4_NL, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0`) and satisfy `data_offset + max_tensor_end == file_size` (`tail=0`); all other rows are derived from `1579b02` headers only and are not file-verified on disk here.

| Group | `ggml_type` (ID) | Block / Bytes | Real Local Evidence (`scratch/models/`) | Contract Status (`6c909ff7`) |
| --- | --- | --- | --- | --- |
| **Dense Float** | `F32` (0), `F16` (1), `BF16` (30) | `1 / 4`, `1 / 2`, `1 / 2` | `F32` (all 18), `F16` (`qwen2.5-fp16`), `BF16` (`gemma-4-E4B`, `Qwen4`, `mmproj`) | `VERIFIED_REAL_MODEL` (`F32`/`F16`/`BF16` norms/tensors; `BF16` matmul backend-dependent — gate via `zwaan_quant_caps` probe). |
| **Legacy Block Quants** | `Q4_0` (2), `Q4_1` (3), `Q5_0` (6), `Q5_1` (7), `Q8_0` (8), `Q8_1` (9) | `32 / {18,20,22,24,34,36}` | `Q4_0`, `Q4_1` (`Qwen3`/`SmolLM2`/`gemma-3`), `Q5_0` (`qwen2.5-q4_k_m`), `Q8_0` (`Qwen4`/mixed) | `Q4_0`/`Q4_1`/`Q5_0`/`Q8_0`: observed in `VERIFIED_REAL_MODEL` mixed checkpoints. `Q5_1`/`Q8_1`: `IMPLEMENTED_UNVERIFIED` (accepted by loader check, unverified on real checkpoint). |
| **K-Quants** | `Q2_K` (10), `Q3_K` (11), `Q4_K` (12), `Q5_K` (13), `Q6_K` (14), `Q8_K` (15) | `256 / {84,110,144,176,210,292}` | `Q2_K`/`Q3_K` (`olmoe`), `Q4_K`/`Q5_K`/`Q6_K` (`gemma-4-E4B`, `qwen2.5-q4_k_m`, `Qwen4`) | `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`: `VERIFIED_REAL_MODEL` in mixed checkpoints. `Q8_K`: activation/internal quant (`IMPLEMENTED_UNVERIFIED` as weight). |
| **IQ Quants** | `IQ2_XXS` (16), `IQ2_XS` (17), `IQ3_XXS` (18), `IQ1_S` (19), `IQ3_S` (21), `IQ2_S` (22), `IQ4_XS` (23), `IQ1_M` (29); `IQ4_NL` (20) | `256 / {66,74,98,50,110,82,136,56}`; `IQ4_NL`: `32 / 18` | `IQ4_NL` (`Qwen4-35B-A3B` shard 1 PLE table) | `IQ4_NL`: `VERIFIED_REAL_MODEL` (storage-backed PLE / CPU). Other `IQ*`: accepted structurally by `ggml_type_size > 0`, **must** be capability-probed per backend (`IMPLEMENTED_UNVERIFIED`) before advertising. |
| **Ternary (BitNet)** | `TQ1_0` (34), `TQ2_0` (35) | `256 / 54`, `256 / 66` | *None on disk* | `EXPERIMENTAL` / `IMPLEMENTED_UNVERIFIED` (declared in `1579b02`, AVX2 kernels in `ggml-cpu/arch/x86/quants.c:1458-1654`; see §6). |
| **Next-Gen / Low-Bit** | `MXFP4` (39), `NVFP4` (40), `Q1_0` (41), `Q2_0` (42), `F8_E4M3` (43) | `32/17`, `64/36`, `128/18`, `64/18`, `1/1` | *None on disk* | `MXFP4`: **`UNSUPPORTED`** (explicitly rejected at `zwaan_arch_desc.cpp:51`, `zwaan_arch_hybrid_desc.cpp:27` pending `format` CPU/SM86 empirical probe). `NVFP4`/`Q1_0`/`Q2_0`/`F8_E4M3`: **`UNSUPPORTED` / `Not Physically Tested`** — declared in `1579b02` `ggml.h`, unverified backend kernels; must fail closed until probed and differential-tested. |
| **Removed Legacy Types** | `Q4_2` (4), `Q4_3` (5), `Q4_0_4_{4,8,8}` (31–33), `IQ4_NL_4_{4,8,8}` (36–38) | `0 / 0` (`REMOVED`) | *None* | **`UNSUPPORTED`** (fail-closed: `ggml_type_size == 0 \|\| ggml_blck_size <= 0`). Use runtime `CPU_REPACK` for `Q4_0`. |
| **Norm / Bias Tensors** | 1D norm & bias tensors | — | `F32` (mostly) | Must be dense float (`F32`, `F16`, or `BF16`; `zwaan_arch_desc.cpp:60-64`). Quantized norms fail closed. |
| **`CPU_REPACK` (opt-in)** | `Q4_0`, `Q4_K` on `*_exps.weight` only | — | Tested on `gemma-4-26B` (`ZWAAN_CPU_REPACK=1`) | **Default OFF** (`ZWAAN_CPU_REPACK` unset). `Q2_K` explicitly **rejected** (Z5 regression). Z6.6 tradeoff validated: `+13.8%` unmatched warm peak vs `10×–58×` slower cold readiness & swap breaches on 31 GiB hosts. |

### 3.1 Mixed Tensor Quantization & `imatrix` Metadata

- **Mixed tensor quantization is first-class:** Real GGUF releases routinely mix dtypes per tensor role (e.g., `qwen2.5-0.5b-instruct-q4_k_m` mixes `Q4_K/Q5_0/Q6_K/Q8_0/F32`; `gemma-4-E4B` mixes `Q4_K/Q5_K/Q6_K/BF16/F32`; `Qwen4-35B-A3B` mixes `IQ4_NL/Q4_K/Q8_0/BF16/F32`). Capability validation **must** inspect every tensor individually, never solely `general.file_type`.
- **Metadata fields (`general.file_type`, `general.quantization_version`, `quantize.imatrix.*`):**
  - `general.file_type` and `general.quantization_version` are already extracted into `ModelMetadata` (`zwaan_gguf_kv.cpp:171-172`). Note `file_type` is descriptive provenance (`enum llama_ftype`), not a guarantee of uniform tensor dtype.
  - `quantize.imatrix.{file,dataset,entries_count,chunks_count}` are **present in 4 local checkpoints** (`gemma-4-E4B`, `Qwen3-0.6B`, `SmolLM2-135M`, `gemma-3-270m`), but **not yet extracted** on `6c909ff7` (`grep imatrix engine/src/` returns zero hits). Z8.2 contract (`format`): extract these read-only for diagnostics, provenance, and quantization audits without changing forward math.

## 4. Strict Separation: Weight Quant vs KV Cache Quant vs Compute Dtype

| Axis | Default | Allowed / Gated Values | Rules & Rejections |
| --- | --- | --- | --- |
| **Weight Quant** | As stored in GGUF (zero mutation) | Verified `ggml_type` per tensor & backend (see §3) | Never re-quantize or silently dequantize at load time. Check block divisibility on `ne[0]`. |
| **KV Cache Quant** | **`F16`** (lossless default, `#68`, `zwaan_native_abi_lifecycle.cpp:108-109`) | - **`F16`**: default (`FA` on/off)<br>- **`Q8_0`**: policy-gated (`balanced_kv`/`fast_k`, `FA != off`, `hd % 32 == 0`, `max_head_dim <= 256`; `#96`)<br>- **`F32`**: STD attention only (`FA == off`)<br>- **`Q4_0`**: **`EXPERIMENTAL`** explicit opt-in only (`FA == true` required for quantized V) | **Mixed per-layer promotion (Z6.4, `zwaan_kv_policy.h:50-64`):** on GPU+FA, layers with `head_dim > 256` (e.g., `gemma-4` global `hd=512`) promote both K and V to `F16` to avoid `MMA_F16` per-step dequant cliff (`2.22×` slower). **Rejected KV dtypes:** `BF16`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ*`, `MXFP4`, `NVFP4`, `FP8` (`zwaan_native_abi_lifecycle.cpp:35`). |
| **Compute / Accum Dtype** | Backend kernel default (`F32` accum on CPU/CUDA dot/MMA where implemented) | Controlled by GGML backend kernels (`1579b02`) | Known inherited GGML caveats (`#35`/`#36`): `fattn-mma-f16` FP16 accum and `Q2_K` MMQ `initcheck` (`30,064` inherited notices in Z6.6). No silent global `FP16`/`FP8` compute override without differential + PPL validation. |

### `Q4_0` KV Quality Caveat (`#37`, `#96`)

`Q4_0` KV remains **`EXPERIMENTAL` and off by default**. Beyond Walsh-Hadamard rotation (`generate_sylvester_hadamard` in `zwaan_kv_policy.h:31-45`), small-model (`0.5B`) quantization drift and long-context EOS shifts (e.g., community `@Alias4D` Windows 32K `q4_0` observation `EOS 53 -> 43` cited in `#96`) require multi-chunk perplexity + task-quality regression gates (`#37`) before any promotion.

## 5. FP8, MXFP4 & NVFP4 Requirements (`#53`, `#37`)

| Format | GGML `1579b02` Enum | Required Before Enabling |
| --- | --- | --- |
| **MXFP4** (`type 39`) | `GGML_TYPE_MXFP4 = 39` (`QK=32, 17B`, `E8M0` scale + 4-bit FP4) | Empirical `ggml_backend_dev_supports_op` + `ggml_mul_mat` numeric check vs `F32` ref on CPU (`libggml-cpu-icelake.so`) and CUDA (`SM86`, `SM75` if claimed), plus real `openai-moe` checkpoint parity & PPL delta (`#53`). Keep fail-closed wherever unverified. |
| **NVFP4** (`type 40`) | `GGML_TYPE_NVFP4 = 40` (`QK=64, 36B`, 4 sub-blocks, E4M3 scale) | Blackwell/CUDA13 kernel audit + non-Blackwell fallback policy (**must** fail closed on `SM75`/`SM86` rather than dequantizing silently!). Basalt comparison (`z4-architecture-matrix.md §4.3`) shows GGUF `UD-Q4_K_XL` (`KLD 0.0675`) beats calibrated NVFP4 (`0.0966`), so GGUF remains primary. |
| **FP8** (`type 43`) | `GGML_TYPE_F8_E4M3 = 43` (`QK=1, 1B`, `is_quantized=false`) | Hardware capability check (`SM89+` native FP8 vs CPU), scale-tensor metadata contract (row/tensor/block scaling), and `F32` numerical parity + anti-amplification refusal on hardware without native kernels. |

## 6. BitNet / Ternary Formats (`#37`) & Packed KV Cache (`#32`)

### 6.1 Native Ternary / BitNet (`#37`)
- **GGML `1579b02` state:** `TQ1_0` (`34`, `QK=256, 54B`) and `TQ2_0` (`35`, `QK=256, 66B`) exist with AVX2 CPU kernels (`ggml-cpu/arch/x86/quants.c:1458-1654`). **`I2_S` is absent** in `1579b02`.
- **Naming caution (Project Zero audit, [`project-zero-cpu-inference.md`](../research/project-zero-cpu-inference.md)):** PrismML's 128-element `Q2_0` is **not** wire-compatible with mainline GGML's 64-element `Q2_0` (`type 42`). Loader checks must validate exact GGML block sizes and tensor byte counts — never alias by name.
- **Promotion gate:** Any ternary/BitNet support requires: (1) backend capability probe, (2) `bitnet.cpp` sub-norm + `ReLU²` graph validation, (3) real BitNet checkpoint parity vs `1579b02`, and (4) multi-chunk perplexity + task-quality regression gate (delta `<= tolerance_pct` vs reference; round-to-nearest activation quantization invariant checked to avoid `+9.7%` truncation-class regressions).

### 6.2 Packed KV / State Cache Research (`#32`)
- **Status:** `SCHEDULED` (research track; **not implemented** on `6c909ff7`). Separate **lossless packing** (bit-exact byte-copy compatible) from **explicit opt-in lossy KV quantization** (byte-changing, invalidates lossless state identity per `zwaan_state_compat.h`).
- **Required evaluation metrics:** compression ratio, encode/decode throughput, write amplification, restoration latency, peak temporary RAM, H2D/D2H transfer reduction, numerical quality (KL/PPL/exact match), and hit-rate-adjusted reuse profitability (amortized end-to-end cost).
- **Unverified external claim:** The externally noted **`35%` smaller / `9%` slower write** packed-cache observation is explicitly **`UNVERIFIED`** — it is **NOT** a Zwaan measurement or claim, and must be independently reproduced or rejected before any implementation.

## 7. Explicitly Rejected Practice: Implicit Lossy LM-Head Requantization

**Status: `REJECTED`** (per `#37`, [`post-alpha-backlog.md:85,104`](../roadmap/post-alpha-backlog.md), and [`project-zero-cpu-inference.md:39`](../research/project-zero-cpu-inference.md)).

- Zwaan **will not** perform implicit, automatic, or default runtime requantization of `output.weight` / LM-head (e.g., `BF16 -> INT4/INT8`).
- **Rationale:** Project Zero's own sweep reports `+4.42%` to `+17.07%` PPL degradation and Mamba-130M failure (`PPL 84.8` `INVALID`). If a user wants a quantized LM head, GGUF stores `output.weight` quantized explicitly with full provenance.

## 8. Safetensors, AWQ & GPTQ Loader / Conversion Strategy

- **Direct runtime loading (`6c909ff7`):** **`UNSUPPORTED`** (fail-closed — `zwaan_gguf_loader.cpp:165` rejects non-`GGUF` magic immediately). Zero Safetensors, AWQ, or GPTQ runtime code exists in `engine/src/`.
- **Strategy:** Keep **GGUF as the sole runtime artifact** (`Ponytail` rule: no duplicate runtime weight loader, no ad-hoc dequant-to-F16 fallback in C++).
  - **Safetensors:** Use offline conversion to GGUF (`convert_hf_to_gguf.py` / verified Zwaan-invoked external converter), preserving exact dtype (`F16`/`BF16`), tokenizer, `chat_template`, and SHA-256 provenance of source checkpoint.
  - **AWQ / GPTQ:** Do **not** silently dequantize packed INT4 group-quantized weights into F16/F32 RAM/VRAM at inference time (violates anti-amplification policy). Support only if an explicit offline lossless/re-quantization converter to a verified GGUF dtype lands with matched KL/PPL quality gates and explicit user consent.

## 9. Multi-Chunk Perplexity & Quality Regression Gates (`#37`, `#61`)

Before promoting any weight quant, KV quant, conversion path, or `CPU_REPACK` dtype beyond `EXPERIMENTAL`:
1. Matched model SHA-256, prompt corpus SHA-256, `n_ctx`, `n_pos`, and backend flags (`use_extra_bufts` / `op_offload` matched for CPU oracle).
2. Single-token sanity check **plus** multi-chunk perplexity delta (`<= tolerance_pct`, e.g., `0.1%` target for lossless/equivalent paths), KL divergence (`mean`/`max`), cosine similarity, `top1`/`top5` overlap, and task-quality smoke check.
3. Explicitly record memory amplification (`peak RSS`, `RssFile`, `RssAnon`, `VRAM Δ`, `swap_delta`) and fail-closed rejection tests for every unsupported dtype.

## 10. Post-Z8 Empirical Probe & Validation Addendum (`2026-12-26`)

- **Loader split & `imatrix`:** `zwaan_gguf_loader.cpp` (`966L` -> `371L`) + `zwaan_gguf_shards.cpp` (`683L`); `zwaan_gguf_kv.cpp` (`436L`) now extracts `quantize.imatrix.*` read-only. GGUF v1/v2/v3 hardening, overflow/duplicate-shard checks, and tied-embedding validation pass `234/234` (`ASan+UBSan+LSan` clean).
- **`zwaan_quant_caps.{h,cpp}` (`167L` / `459L`) empirical probe (`1579b02`, `libggml-cpu-icelake.so` + RTX 3050 Ti `SM86`, raw JSON `scratch/z8-results/format/ggml_quant_probe.json`):**
  - `GGML_TYPE_MXFP4` (`39`): **`VERIFIED_SYNTHETIC`** for `ggml_mul_mat` (`N=1,8`) and `ggml_get_rows` on CPU + SM86 (`cpu_vs_cuda d1=d8=9.54e-07`, `fa_kv`: CPU=1, CUDA=0). `ggml_mul_mat_id` unprobed & no local real MXFP4 GGUF -> stays fail-closed in `zwaan_arch_desc`.
  - `GGML_TYPE_NVFP4` (`40`) & `GGML_TYPE_F8_E4M3` (`43`): `ggml_needs_scale=true` -> plain `ggml_mul_mat()` aborts; strictly fail-closed on standard non-scaled graphs (`NVFP4` also lacks CUDA `get_rows`).
  - `GGML_TYPE_TQ1_0` (`34`) & `GGML_TYPE_TQ2_0` (`35`): **CPU-only** (`cuda` `mm_n1/mm_n8/get_rows/fa_kv = 0`); `Q1_0`/`Q2_0`/`IQ1_*`/`IQ2_X*` remain `ImplementedUnverified` (synthetic only; never conflate with `VERIFIED_REAL_MODEL`).
- **Measured `#37` KV & weight drift (`qwen2.5-0.5b`, SM86, `FA=1`, multi-chunk EN+TR PPL):**
  - Weight drift vs `FP16` (`103.756`): `Q4_K_M` `+4.731` (`KL=0.0840`, `7/9`), `Q4_0` `+27.599` (`KL=0.6506`, `6/9`).
  - KV drift on `qwen2.5-q4_k_m` vs `F16` KV (`108.487`): `Q8_0` `+8.114` (`KL=0.0867`, `9/9`, oracle `KL=0.0`); **`Q4_0` `+665.685` (`PPL 774.173`, `KL=3.7120`, `cos=0.4763`, `Top-1=1/9`, oracle `KL=0.0`)** — confirms keeping `Q4_0` KV strictly `EXPERIMENTAL` and off default.
- **Note on `zwaan_quant_caps` vs C ABI `Q4_0` KV:** `validate_kv_quant()` requires `allow_q4_0_experimental=true`; C ABI `zwaan_native_abi_lifecycle.cpp:32` treats explicit `ZWAAN_KV_DTYPE_Q4_0` enum as opt-in and rejects when `flash_attn=false`.
