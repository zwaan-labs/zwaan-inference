# Z10-Final Wave 1.3 SM75 Reference Parity Report (`llama.cpp` `1579b02` vs Zwaan C99 ABI)

> **Environment classification:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`).
> **Never merge or label these numbers as RTX 3050 Ti SM86 results.**
> Stored strictly under `docs/measurements/z10f-colab-sm75/closure-ref-parity/`; all prior directories remain untouched.

## 1. Provenance, Hardware Match & CU Accounting

- **Integrated commit / engine tree:** `1dd2329faad906e330368e60b2b33b63e10a56e4` (`engine` tree `add0e524d2ccf22cb7242df357c6699f2d695d05`, runner commits `7ebc17d` / `0bb08c3`).
- **C0 / GGML:** `PASS` (`abi_exports=47`, `zero_libllama_libgomp=True`, unmodified `1579b02545274244eb159d204218d8dfab37baf0`, `ggml_unmodified_clean=True`, Tier-1 `0.1.0b5` `libggml-cuda.so` + isolated `cu12` libs).
- **Reference build:** unmodified `llama.cpp` `1579b02` (`libllama.so` + `libggml-cpu.so` + copied `libggml-cuda.so`) evaluated via standalone `/tmp/llama_ref_probe` vs `/tmp/zwaan_ref_probe` (frozen 47-function C99 ABI, zero Zwaan repo changes).
- **HW compatibility vs `closure-validation/`:** `errors=[]`, `warnings=[]` (`Tesla T4` CC `7.5`, `15360 MiB`, driver `580.82.07`, `70 W`, `8` vCPU Xeon AVX-512 incl. `avx512dq`, `avx512vnni=false`, `52214 MiB` RAM, `nvcc 13.0.88`, `g++ 13.3.0`).
- **Teardown & CU:** `task-596` (`0.18 CU`, link fix needed) + `task-615` (`0.23 CU`, `10m32s`, `session_terminated: true`) = **`0.41 CU`**. Final: `No active sessions found on server`, `Active assignments: 0`, `Usage rate: 0.00/hr`, balance **`3817.69 CU`** (cumulative F1 delta **`4.11 CU`** from `3821.80`).

## 2. Full-Vocab First-Token Logits & 16-Token Greedy Parity (`"The capital of France is"`)

| Model | Repo @ Rev | `llama_cpu` vs `zwaan_cpu` | `llama_gpu` vs `zwaan_gpu` | `llama_cpu` vs `llama_gpu` | Tok Exact (CPU / GPU / L-C==G) |
|---|---|---|---|---|---|
| `plamo2` | `mmnga/plamo-2-1b-gguf` @ `aaaa8e55117b` | `missing_logits_file` | `missing_logits_file` | cos=`None` max=`0.0` mean=`None` nf=`100000` | `False` / `False` / `False` |
| `gpt2` | `mradermacher/gpt2-GGUF` @ `0cda0c2b1459` | cos=`1.0` max=`0.0` mean=`0.0` nf=`0` | cos=`1.0` max=`0.0` mean=`0.0` nf=`0` | cos=`0.99998385` max=`4.365952` mean=`1.479806` nf=`0` | `True` / `True` / `False` |
| `falcon_h1` | `tiiuae/Falcon-H1-0.5B-Instruct-GGUF` @ `9bf0c2d4391c` | cos=`0.99997914` max=`0.467129` mean=`0.088652` nf=`0` | cos=`0.99997969` max=`0.426044` mean=`0.084466` nf=`0` | cos=`0.99992614` max=`1.034204` mean=`0.16157` nf=`0` | `True` / `True` / `True` |
| `lfm2` | `LiquidAI/LFM2-350M-GGUF` @ `8fdc9d526b7e` | `missing_logits_file` | `missing_logits_file` | `missing_logits_file` | `False` / `False` / `False` |

## 3. Per-Model Findings (Honest)

### 3.1 `plamo2` (`mmnga/plamo-2-1b-gguf` @ `aaaa8e55117b`, `dl_sha16=8a25e686d3c8e3e1`)
- **Root cause CONFIRMED upstream / checkpoint-side — NOT a Zwaan graph bug:** unmodified `llama.cpp` `1579b02` fails **identically** on both `"The capital of France is"` (`[1097, 3849, 1079, 7148, 45119]`) and `syn64`:
  - `llama_cpu` (`1579b02`): `all_equal=true`, **all `100,000` logits = `0.0`**, `gen_tokens=[0]*16`.
  - `llama_gpu` (`1579b02`, T4 SM75): **`nonfinite=100,000/100,000`** (100% NaN/Inf).
- **Zwaan C99 ABI tokenizer gap:** `zwaan_model_load` rejected `mmnga/plamo-2-1b-gguf` with `unsupported tokenizer.ggml.model 'plamo2' (supports 'gpt2', 'gemma4', 'llama' SPM, 't5' UGM)` (whereas `z5_native_bench` bypassed tokenizer loading and reproduced the exact same CPU `[0]*16` + GPU non-finite logits).
- **GGUF header (`ver=3`, `218` tensors, `35` KV):** `plamo2.context_length=10485760`, `plamo2.ssm.group_count=0`, `head_count=16`, `head_count_kv=[0,1,...]`, `blk.0.ssm_a` F32 `[32]`, `blk.0.ssm_x.weight` Q4_0 `[4096,256]`, `blk.0.ssm_dt.weight` Q4_0 `[128,32]`, `blk.1.attn_q_norm.weight` F32 `[128,16]`.

### 3.2 `gpt2` (`mradermacher/gpt2-GGUF` @ `0cda0c2b1459`, `dl_sha16=371425b33a2f6ec6`)
- **`#26` CLOSED 100%:** Zwaan matches unmodified `llama.cpp` `1579b02` **bit-identically** (`cosine=1.0`, `max_abs=0.0`, `mean_abs=0.0`, `16/16` tokens) on **BOTH** CPU (`[262, 3139, 286, 262, 995, ...]`) and SM75 GPU (`[262, 3139, 286, 262, 2066, ...]`).
- `llama_cpu` vs `llama_gpu` itself diverges identically (`cos=0.99998385`, `max_abs=4.365952`, `mean_abs=1.479806`) — confirming 100% upstream GGML `GGML_GELU_FP16` LUT (CPU) vs `tanhf` F32 (CUDA) from Wave B.

### 3.3 `falcon_h1` (`tiiuae/Falcon-H1-0.5B-Instruct-GGUF` @ `9bf0c2d4391c`, `dl_sha16=05bf28a1fdb3ffe9`)
- **Post-NeoX (`44bf69d`) FULL PASS:** **`16/16` token-exact** across ALL 4 arms (`llama_cpu == zwaan_cpu == llama_gpu == zwaan_gpu`, `[16430, 537, 228, 709, 227, ...]`).
- Full-vocab first-token parity: CPU `cos=0.99997914` (`max_abs=0.467129`, `mean=0.088652`), GPU `cos=0.99997969` (`max_abs=0.426044`, `mean=0.084466`) — **tighter** than `llama.cpp` CPU-vs-GPU (`cos=0.99992614`, `max_abs=1.034204`).

### 3.4 `lfm2` (`LiquidAI/LFM2-350M-GGUF` @ `8fdc9d526b7e`, `dl_sha16=8e3ebc1c608dc868`)
- **NOT MEASURED (`HARNESS_UTF8_DECODE_ERROR`):** `colab_z10f_ref_parity.py` `_run_probe` ran `subprocess.run(..., text=True)` without `errors='replace'`, hitting byte `0xc4` at pos `3216` in `llama_ref_probe` output on CPU; GPU/Zwaan arms skipped. Re-run with `errors='replace'` if `lfm2` ref parity is requested.

## 4. Artifacts

- `ref_parity_result.json`, `host_outcome.json`, `attempt1_host_outcome.json`, `cu_accounting.json`, `closure_done.json`, `closure_hb.json`, `src_meta.json`, `c0_result.json`, `hw_fingerprint.json`, `build_fingerprints.json`, `worker.log`, `ref_parity.log`
