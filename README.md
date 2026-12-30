<div align="center">

<img src="assets/branding/zwaan.png" width="160" alt="Zwaan Inference swan mascot">

# Zwaan Inference

**Hardware-adaptive LLM inference engine built with Rust, C++, and CUDA — native GGUF execution and heterogeneous memory management.**

[![CI](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/zwaan-labs/zwaan-inference?include_prereleases)](https://github.com/zwaan-labs/zwaan-inference/releases)
[![C99 ABI](https://img.shields.io/badge/C%20ABI-v1%20(zero%20libllama)-0a1633.svg)](include/zwaan_engine.h)

[Why Zwaan](#why-zwaan) · [Quick Start](#quick-start) · [Hardware Matrix](#hardware-support-matrix) · [Performance](#performance-highlights) · [Architecture](#architecture) · [Docs](#documentation) · [Roadmap](#roadmap) · [Türkçe](README_TR.md)

</div>

---

- **Zero `libllama` native engine (`47/47` frozen C99 ABI v1):** Independent GGUF v2/v3 loader (`split.*`, `quantize.imatrix.*`), contiguous (default) and opt-in paged KV cache (`O(B·bs)` ABA-guarded chained prefix attach, heterogeneous per-layer KV, COW, migration), hybrid DeltaNet/HC/QSA/PLE state, layer-major MoE streaming (`n_cpu_moe` + `P3` wired), `52/52` exact tokenizers across 9 local families (`gemma3` SPM, `gemma4`, `olmoe`, `Qwen2/3/3.5/4`, `SmolLM2`), fail-closed chat templates, and closed-loop `D-11` sequence-aware safety (`zwaan.d11_boundary.v1`).
- **GGML patch honesty (`D-04`):** **0 GGML patches** on unmodified upstream GGML `1579b02` — the interim CPU-only `pr33386` patch was **removed in `f43162f`** (Wave 3A confirmed zero regression across dense CPU `qwen2_q40`/`gemma3_q40`/`qwen35_q40` and MoE `olmoe_q40`/`olmoe_q4km`, bit-exact `77e4d280e5e8412f`, using `ZWAAN_CPU_REPACK={0,1,native}`). *(Historical `v0.1.0-beta.5` archives shipped `pr33386`.)*
- **Optional extension ABI & storage (`0f5fc9d`):** Unified `libzwaan_native_ext` exposes **`57/57` additive C99 symbols** (`include/zwaan_{encode,encdec,mm,spec,diffusion}.h`; zero `libllama`/`libmtmd`/`libgomp`/`libpython`/`liburing`) while `libzwaan_native_engine` remains frozen at **`47/47`**. Includes **Engram/PLE 3-tier budgeter & bounded async IO ring** (`6b9ba72`, optional `io_uring` OFF by default, `pread` fallback) and **default-OFF Adaptive Speculative decoding** (`ZWAAN_SPEC_MODE_OFF`; opt-in `AUTO`/`FORCE` — see SM75 caveats below).
- **Stage 4 verified highlights (`i5-11300H` + `RTX 3050 Ti` 4 GB, `no_turbo=0 @ 4.4 GHz`, Dynamic Boost `60–90 W`):** Up to **`344.0 tok/s`** `Qwen2.5-0.5B Q4_0` decode on unmodified `b9894d9c` *(hardware delta `+2.19%..+8.15%` vs `low-power` Stage 1; `>60W` bursts `0.543–0.771s` / `3–4` samples at `73.48–84.22W`, continuous `>=1.0s` `>60W` `NOT_TESTED`)*. Integrated Z10-B.6 (`61c1824` vs `b9894d9c` pure software delta): **parity-neutral / non-regressing (`4/4 PASS`, `tok_eq=True`, `sw_d=0.0 MiB`, `ΔVRAM=0.0 MiB`)**, `132/132` CMake, `20/20` C++ suites, `216/0` Rust tests ([`b6-integrated-final-report.md`](docs/measurements/z10b-validation/b6-integrated-final-report.md)). Prior `G3-P` matched vs vanilla `1579b02`: `331.8` vs `297.5 tok/s` (`+11.5%`, `~268 MiB` lower peak VRAM on tested `Q4` configs — prefill trade-offs disclosed below).
- **Single-command Linux `x86_64` wheels:** `pip install --pre "zwaan-inference==0.1.1a1"` (zero Python deps, `ZERO_LIBGOMP`) or `pip install --pre "zwaan-inference[cuda]==0.1.1a1"` (disjoint CUDA 12.8 plugin, zero bundled NVIDIA binaries). *Apache-2.0 core — Free Engine, Paid Expertise; zero telemetry/phone-home.*

<p align="center">
  <img src="assets/branding/benchmark-overview.svg" alt="Zwaan Native vs Vanilla llama.cpp 1579b02 Decode Throughput and Peak VRAM chart">
</p>

## Why Zwaan?

Consumer GPUs (4–8 GB VRAM) sit awkwardly between small models that fit easily and large MoE or long-context models that stall over PCIe or crash with OOM. Zwaan focuses on three concrete engineering problems:

- **Dynamic hardware-aware execution planning:** Inspects GGUF metadata, physical GPU topology (PCI bus deduplication across CUDA/Vulkan), host RAM, swap, cgroup limits, and Linux PSI before allocating memory — rejecting impossible plans with explicit budget reasons instead of crashing mid-load.
- **Native execution control:** Owns its public C99 ABI ([`include/zwaan_engine.h`](include/zwaan_engine.h)), GGUF loader, buffer pool, KV cache, BPE tokenizer, and execution lifecycle over a swappable GGML compute substrate — running native models with zero `libllama` dependency.
- **Heterogeneous low-VRAM memory optimizations:** Layer-major double-buffered MoE prefill (P3), dynamic host RAM residency control, and tiered host/GPU KV placement for large models on constrained GPUs.

## Quick Start

### 1. Install on Linux `x86_64` (Native Wheel — Zero `libllama`)

The prebuilt Linux `x86_64` `zwaan-inference` wheel (`manylinux_2_28_x86_64`) bundles the `libzwaan_native_{core,runtime,engine}` C++/GGML CPU runtime (`ZERO libllama`), the `zwaan` CLI, the `zwaand` daemon, and both `NativeEngine` and `ZwaanClient` Python APIs with zero third-party Python dependencies:

```bash
pip install --pre "zwaan-inference==0.1.1a1"
zwaan --version
zwaan plan --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

Run native zero-`libllama` Qwen2 inference directly from Python (supports greedy argmax as well as seeded stochastic `SamplingParams` with `temperature`, `top_k`, `top_p`, `min_p`, penalties, and `stop_tokens`/`stop_sequences`):

```python
from zwaan import NativeEngine, SamplingParams

with NativeEngine() as engine:
    with engine.load_model("/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf") as model:
        print(model.generate("Explain KV cache paging in 3 sentences:", max_tokens=64, sampling=SamplingParams(temperature=0.0)))
```

Or from the bundled CLI:

```bash
zwaan chat --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --temp 0 --max-tokens 64 "Explain KV cache paging in 3 sentences."
```

> **Platform & CUDA scope (`v0.1.1-alpha.1`):**
> - **Linux `x86_64` CPU (`v0.1.1-alpha.1`):** ships in the default PyPI `manylinux_2_28_x86_64` wheel (`pip install --pre "zwaan-inference==0.1.1a1"`; `Apache-2.0` + GGML `MIT`, zero `libllama`, zero `libgomp`). Release wheel builds with `-DGGML_OPENMP=OFF` and `GGML_CPU_ALL_VARIANTS=ON`.
> - **Linux `x86_64` NVIDIA CUDA (`v0.1.1-alpha.1`):** disjoint CUDA 12.8 plugin (`zwaan-inference-cuda==0.1.1a1`, owning only `zwaan_cuda/_lib/libggml-cuda.so`, zero bundled NVIDIA binaries): `pip install --pre "zwaan-inference[cuda]==0.1.1a1"`. ZAEF GLM opt-in (`default-OFF`) and Z10-F verification ran on **Colab Tesla T4 (SM 7.5, CUDA `13.0`)**; release packaging targets **CUDA `12.8`**. RTX 3050 Ti (SM 8.6) was not re-run for `v0.1.1-alpha.1`.
> - **Windows `x86_64` (`v0.1.1-alpha.1`, portable ZIPs via GitHub Releases):** separate CPU (hosted CI only) and CUDA 12.8 (**compile-only CI**; `75-virtual;80-virtual;86-real;89-real`) portable ZIP archives (no Windows PyPI wheels). Prior `v0.1.0-beta.2` physical validation covered **RTX 3050 Ti 4 GB (SM 8.6)** + `Qwen2.5-0.5B-Instruct Q4_0` only (`SM 7.5`/`8.0`/`8.9`, Z6–Z10-F, and ZAEF GLM opt-in changes `NOT_TESTED` physically on Windows). Requires external NVIDIA driver, `vc_redist.x64.exe`, and CUDA 12.8 runtime DLLs. See [Windows Installation](docs/installation/windows.md).
> - **macOS `arm64` & `x86_64` (`v0.1.1-alpha.1`, experimental — hosted CI CPU only):** unsigned, un-notarized portable `.tar.gz` archives on GitHub Releases (no macOS PyPI wheels). CPU verified on `macos-15` & `macos-15-intel` (`x86_64` **bit-exact** vs Linux GCC; physical Mac `NOT_TESTED`). Metal compiles with embedded shaders (`libggml-metal.so`) but remains **compile-only / `NOT_TESTED`** on physical Mac hardware. See [macOS Installation](docs/installation/macos.md) and [macOS Compatibility Matrix](docs/architecture/macos-compatibility-matrix.md).
> - **Linux ARM64, ROCm:** unsupported for prebuilt native binaries — installing from sdist provides the pure-Python `ZwaanClient` HTTP/SSE client SDK only.

### 2. Build from Source (CUDA, Reference Backend, or Development)

```bash
git clone https://github.com/zwaan-labs/zwaan-inference.git
cd zwaan-inference
cargo build --manifest-path rust/Cargo.toml --release --bins
./scripts/install_zwaan.sh
```

See [Building from Source](docs/installation/building-from-source.md) for standalone native CUDA/CPU CMake builds and the optional temporary `llama.cpp` reference adapter.

### 3. Start the OpenAI-Compatible Daemon (`zwaand`) & Connect via HTTP/SSE

```bash
zwaan start --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --num-ctx 2048 --port 8090 --wait
```

```python
from zwaan import ZwaanClient

client = ZwaanClient("http://127.0.0.1:8090")
for ev in client.chat_stream([{"role": "user", "content": "Explain KV cache paging in 3 sentences."}], temperature=0.0):
    if ev.event == "token":
        print(ev.data["content"], end="", flush=True)
```

## Supported Architectures

Full 15-dimension / 20-family matrix: [`docs/architecture/z8-capability-matrix.md`](docs/architecture/z8-capability-matrix.md) & [`docs/guides/matrices-and-limitations.md`](docs/guides/matrices-and-limitations.md). *(Auto-refresh markers below are reserved for `tools/validation/generate_compat_docs.py` after Z10-F integration.)*

<!-- GENERATED:COMPAT_TABLE_START -->
<!-- Generated from docs/architecture/compatibility-registry.json (rev 2026-12-28, baseline 0f5fc9d) -->

| Status | Count | Representative Architectures (`general.architecture`) |
| --- | ---: | --- |
| `VERIFIED_REAL_MODEL` | 45 | `olmo`, `olmo2`, `olmoe`, `openelm`, `ernie4_5`, `starcoder2`, `bloom`, `gptneox`, `bert`, `jina-bert-v2`, *(+35 more)* |
| `VERIFIED_SYNTHETIC` | 112 | `jamba`, `afmoe`, `arcee`, `nanbeige`, `baichuan`, `ernie4_5-moe`, `starcoder`, `seed_oss`, `codeshell`, `cohere2`, *(+102 more)* |
| `PARTIAL` | 2 | `gemma4-moe`, `plamo2` |

*Total tracked canonical entries: **159** (33 reusable primitives, 44 `ggml_type` enums from pinned GGML `1579b02`). Full matrix: [`docs/architecture/compatibility-registry.json`](docs/architecture/compatibility-registry.json).*
<!-- GENERATED:COMPAT_TABLE_END -->

> Native execution never silently falls back to the legacy reference backend. Original model files are always opened read-only (`D-10`). Multi-GPU (`zwaan_mgpu_*`) and distributed (`zwaan_core::distributed`) modules are **`VERIFIED_SYNTHETIC` only** — physical multi-GPU remains **`HARDWARE_BLOCKED` / `NOT_TESTED`**.

## Hardware Support Matrix

| Hardware / Backend | Status | Verification Scope |
| --- | --- | --- |
| **NVIDIA CUDA (RTX 3050 Ti 4 GB, SM 8.6)** | **Supported (`VERIFIED`)** | Primary dev/test GPU; native Qwen2 (Z0.2 + Z1.0/Z1.1 + PyPI wheels) + reference Gemma-4 / Qwen4 |
| **NVIDIA CUDA (Tesla T4 SM 7.5)** | **`VERIFIED` (`COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`)** | Separate from RTX 3050 Ti `SM86` (`9.86 CU` cum. F1, `994.79 CU` left, `session_terminated: true`, `0` active): **34-ckpt** `33/34 OK` (`1/34 CPU_ONLY_OK` `plamo2`; Wave 3A confirmed `mmnga/plamo-2-1b-gguf` `Q8_0` emits `nonfinite=100,000/100,000` in upstream `llama.cpp 1579b02` too, while `plamo2` tokenizer loads cleanly); Wave 3A zero regression post-`pr33386` (`f43162f`), `lfm2` post-NeoX `16/16` exact (`cos=1.0` CPU / `0.99985` GPU), `5/10` new HF OK (`bge_small`, `nomic_embed`, `jina_small`, `embeddinggemma`, `lfm3` `121.22 dec / 2438.52 pp`), `#39` KV reuse (`mig_rc=[8,0]` GPU->host `UNSUPPORTED`); ModernBERT `ChrisGVE` cosine **`0.99276699`** (`>=0.99` PASS). `Qwen4-35B-A3B UD-Q4_K_M` (`ec_slots=2048`, `100 tok/s` research target only): R3 `ctx=8192/512` `25.50 tok/s` peak (`22.47` mean, `32/32` vs `oo=0 13.135`); Phase D Part 1 (`SESSION_DEAD` in `6b`) `+24.1%`/`-11.2%`/`+42.7%` vs `oo=0`; Step 2 `ec_slots` A/B/A resolved order artifact (`16.68` vs `17.17`), real `blk.40` `NativeMtpDrafter` `15/15 rc=0` (`50.0%–100.0%` acc, slower `3.35–5.14`). Phase 2 (`0.83 CU`): `dflash2` `probe==load` fixed (`"missing DFlash2 tensor: enc_output_norm.weight"`), `AUTO` `15/15 rc=0`, `save_recurrent_snapshot` `xfer_us` exposed (`672–946` / `399–803` / `2120–2714 ms`). **`[UNVERIFIED]`:** `ablation_groups` not reached at `max_wait_s=900`, `fallback_events=0` in 32-tok horizon, `editing k=1 (draft_len=0)` `pos=29` & `nl k=4` `pos=1` MoE top-`k` divergences. See [`closure-phase-d-spec-v2/SUMMARY.md`](docs/measurements/z10f-colab-sm75/closure-phase-d-spec-v2/SUMMARY.md). |
| **NVIDIA CUDA (L4 SM 8.9 / A100 SM 8.0)** | **Compiled multi-arch (`NOT_TESTED` physically)** | Included in CUDA 12.8 PTX/SASS targets; physical native matrix **`HARDWARE_BLOCKED` / `NOT_TESTED`** (`#42`) |
| **CPU x86_64 (Linux, AVX2)** | **Supported (`VERIFIED`)** | Native GGUF loader, tokenizer, Qwen2 CPU execution, Rust CI |
| **Windows x86_64 CPU (MSVC, AVX2)** | **`NOT_TESTED` post-`beta.2`** (hosted CI verified) | `windows-x86_64-cpu.zip` (GitHub Releases; no Windows PyPI wheel). Prior `v0.1.0-beta.2` Qwen2.5-0.5B `Q4_0` teacher-forced vs Linux CPU: `15/16` (`fa=true`, peak diff `0.675467`, step-12 margin `0.022440`), `16/16` (`fa=false`) |
| **Windows x86_64 CUDA 12.8 (RTX 3050 Ti SM 8.6)** | **`NOT_TESTED` post-`beta.2`** (compile-only CI) | `windows-x86_64-cuda.zip` (external driver + VC++ redist + CUDA 12.8 runtime DLLs; CUDA 13.5 coexistence verified in `beta.2` on `Qwen2.5-0.5B Q4_0` `16/16` teacher-forced vs Linux CPU). `SM 7.5`/`8.0`/`8.9` and non-Qwen2 Windows runs remain `NOT_TESTED` |
| **Intel Integrated GPU (Vulkan UMA)** | **Experimental (`VERIFIED` discovery)** | UMA classification & PCI dedup verified; P3/S1 RAM->RAM copies disabled |
| **AMD ROCm / HIP** | **Compile-only (`NOT TESTED` on hardware)** | Compiles via HIP shim; physical MI300X/RDNA validation pending |
| **NVIDIA Blackwell (SM 10.0/12.0)** | **`NOT TESTED`** | No physical hardware access yet |
| **Apple Silicon (`arm64` macOS CPU)** | **Experimental (`VERIFIED` hosted CI CPU)** | `macos-15` (`Qwen2.5-0.5B Q4_0`, 47 ABI symbols, zero `libllama`). vs Linux CPU: `12/13` teacher-forced (`fa=true`, step-12 margin `0.02244`, peak diff `0.678622`), `16/16` (`fa=false`). Unsigned/un-notarized `.tar.gz`; physical Mac `NOT_TESTED` |
| **Apple Silicon (`arm64` macOS Metal)** | **`EXPERIMENTAL` / `NOT_TESTED`** | Compiles with embedded shaders (`libggml-metal.so`); `MTL0` `integrated_uma` discovery verified on hosted CI (advisory working set), `FlashAttention` (`GGML_PREC_F32`) failed closed on paravirtual Metal. Physical Apple Silicon validation wanted |
| **Intel macOS (`x86_64` CPU)** | **Experimental (`VERIFIED` hosted CI CPU)** | `macos-15-intel` (AVX2 portable, `Qwen2.5-0.5B Q4_0`, zero `libllama`). **Bit-exact (`0.0`, `16/16`)** vs Linux CPU on both `fa=true` and `fa=false`. Unsigned/un-notarized `.tar.gz`; physical Mac `NOT_TESTED`; runner retires Aug/Nov 2027 |
| **Intel macOS (`x86_64` Metal)** | **`EXPERIMENTAL` / `NOT_TESTED`** | Compiles with embedded shaders (`libggml-metal.so`); paravirtual Metal failed closed on `FlashAttention` (`GGML_PREC_F32`) |

See [Hardware Compatibility](docs/hardware/compatibility.md) for detailed driver, memory, and regime notes.

## Performance Highlights

Zwaan reports **Native Engine**, **Patched Reference Engine**, and **Vanilla Upstream `llama.cpp`** results strictly separately, keeping warm vs. cold cache regimes distinct. All numbers below are measured on **RTX 3050 Ti Laptop GPU (4 GB VRAM, SM 8.6), 32 GiB RAM, Linux x86_64**.

### 1. Native Engine vs. Vanilla Upstream `llama.cpp` (`1579b02`) — `Qwen2.5-0.5B-Instruct` (`VERIFIED`)

Matched comparison on **RTX 3050 Ti Laptop GPU (4 GB VRAM, SM 8.6), Intel i5-11300H (4 threads), 32 GiB RAM, Linux x86_64**, `ngl=99`, `FlashAttention` ON, symmetric Walsh-Hadamard KV rotation on quantized KV, `n=5` rotated mirror trials per workload, warm vs. cold page cache strictly separated. Raw data: [`v3_integration_perf_gate.json`](docs/measurements/v3-integration/v3_integration_perf_gate.json) (integrated `libzwaan_native_engine.so` via `zwaan_engine.h`), [`c1_final_three_arm_matched.json`](docs/measurements/g3p-perf-sprint/c1_final_three_arm_matched.json) (full 19-workload G3-P C1 matrix), and [`G3P_FINAL_REPORT.md`](docs/measurements/g3p-perf-sprint/G3P_FINAL_REPORT.md).

- **Verified highlights (strictly scoped to `Qwen2.5-0.5B-Instruct` on RTX 3050 Ti 4 GB, `n=5`, vs. vanilla `llama.cpp` `1579b02`):**
  - **`331.8 tok/s`** integrated native `Q4_0` (`256p`) decode median — **`+11.5%` faster** than vanilla `llama.cpp` `1579b02` (`297.5 tok/s`) with GPU-side greedy argmax (up to `332.7 tok/s` at `15p` in G3-P C1), and **`+2.2%` to `+5.4%`** faster even when copying full `608 KiB` vocabulary logits to host every token (`312.4` vs. `296.4 tok/s` `Q4_0`; `275.5` vs. `264.0 tok/s` `Q4_K_M`; `140.6` vs. `137.5 tok/s` `F16`).
  - **Prefill transparency (where Zwaan trails vanilla):** single-shot 1st-call warm prefill currently trails vanilla `llama.cpp` `1579b02` by **`3.7%–11.9%`** (`3,123.5` vs. `3,287.9` `F16`; `7,013.7` vs. `7,965.3` `Q4_0` `256p`; `4,448.9` vs. `4,892.8` `Q4_K_M` `256p`; `12,175.7` vs. `12,656.6` `Q4_0` `2048p`; `10,507.1` vs. `10,910.0` `Q4_K_M` `4096p`) due to `~4–14 ms` first-call cuBLAS/VMM initialization (`13,868–14,146 tok/s` steady-state `Q4_0` `256p`), and cold-disk prefill trails (`1,860.3` vs. `3,307.5 tok/s`) because lazy CPU `token_embd` mmap pages fault on first prefill instead of during load.
  - **`~268 MiB` lower peak VRAM** in tested `Q4_0` / `Q4_K_M` (`n_ctx=2048`, `n_ubatch=512`) configurations (`408 / 450 MiB` vs. `676 / 718 MiB`). Allocation-level cause: vanilla `sched_reserve` reserves `n_outputs = n_ubatch = 512` logits (`305.77 MiB` compute buffer on 151,936-vocab Qwen2.5), whereas Zwaan Native reserves `n_outputs = 1` (`34.01 MiB`, expanding dynamically only when multi-output `logits_mask` is requested). This saving scales as `~(n_ubatch - 1) × n_vocab × 4 B` and does **not** generalize as a fixed constant to smaller-vocabulary models.
  - **`1.30–1.55×` faster warm model load** (`208–223 ms` vs. `310–324 ms` on `Q4_0` / `Q4_K_M`, after the pressure-gated B5 page-cache reclaim fix) and **`-4.0%` faster cold load + TTFT** (`1,508.2 ms` vs. `1,571.1 ms` `Q4_K_M`).
  - **`7/7` integrated greedy output hash parity** (`19/19` in G3-P C1 + `801/801` bit-exact intermediate tensors + `72/72` KV tensors + `22/22` tokenizer parity + `10/10` attention/KV dispatch parity) with **zero `libllama` linkage or runtime load**.

| Workload (`Qwen2.5-0.5B-Instruct`, `n=5` median) | Vanilla `llama.cpp` (`1579b02`) Decode / Prefill | Zwaan Native (`libzwaan_native_engine`, `0` `libllama`) Decode / Prefill | Decode Delta vs. Vanilla | Warm/Cold Load (Van → Zwaan) | Peak VRAM (Van → Zwaan) | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `F16` + `F16` KV, `256p/64d` (warm) | `138.1` / `3,287.9 tok/s` | **`144.2`** / `3,123.5 tok/s` | **`+4.3%`** (`+2.2%` full logits) | `553.6` → **`427.0 ms`** | `1,304` → **`1,034 MiB`** | Exact hash |
| `Q4_0` + `F16` KV, `256p/64d` (warm) | `297.5` / `7,965.3 tok/s` | **`331.8`** / `7,013.7 tok/s` | **`+11.5%`** (`+5.4%` full logits) | `309.7` → **`208.5 ms`** | `676` → **`408 MiB`** | Exact hash |
| `Q4_K_M` + `F16` KV, `256p/64d` (warm) | `266.4` / `4,892.8 tok/s` | **`291.9`** / `4,448.9 tok/s` | **`+9.5%`** (`+4.3%` full logits) | `323.2` → **`222.2 ms`** | `718` → **`450 MiB`** | Exact hash |
| `Q4_K_M` + `Q8_0` KV (rot), `256p/64d` (warm) | `256.7` / `4,608.1 tok/s` | **`280.6`** / `4,258.1 tok/s` | **`+9.3%`** | `322.6` → **`220.8 ms`** | `712` → **`444 MiB`** | Exact hash |
| `Q4_0` + `F16` KV, `2048p/64d` (warm) | `280.4` / `12,656.6 tok/s` | **`311.4`** / `12,175.7 tok/s` | **`+11.0%`** | `312.8` → **`207.8 ms`** | `684` → **`414 MiB`** | Exact hash |
| `Q4_K_M` + `F16` KV, `4096p/64d` (warm) | `242.6` / `10,910.0 tok/s` | **`264.4`** / `10,507.1 tok/s` | **`+9.0%`** | `324.2` → **`222.8 ms`** | `752` → **`482 MiB`** | Exact hash |
| `Q4_K_M` + `F16` KV, `256p/64d` (**cold** disk) | `254.0` / `3,307.5 tok/s` | **`263.6`** / `1,860.3 tok/s`\* | **`+3.8%`** | `1,493.7` → **`1,370.6 ms`** | `718` → **`450 MiB`** | Exact hash |

*\*Honest scope & caveats:*
- **Not a general claim over `llama.cpp`:** These native benchmarks cover **only `Qwen2.5-0.5B-Instruct`** on RTX 3050 Ti 4 GB vs. `llama.cpp` revision `1579b02`. Do not extrapolate them to larger models, untested GPUs, or newer upstream revisions.
- **Cold prefill vs. cold load+TTFT:** Zwaan leaves `token_embd` lazily mmap-ed on CPU, so on a cold page cache those embedding pages fault on first prefill (`137.6 ms` vs. `77.4 ms` TTFT) instead of during model load (`1,370.6 ms` vs. `1,493.7 ms`); combined cold `load + TTFT` is **`1,508.2 ms` vs. `1,571.1 ms` (`-4.0%`)**. First-call warm prefill includes `~4 ms` cuBLAS/VMM warmup (`13,868–14,146 tok/s` steady-state `Q4_0` `256p` prefill).
- **`Q4_0` KV cache is experimental (not default):** Native defaults to `F16` KV; `Q8_0` KV with Walsh-Hadamard rotation achieves `97.7%` teacher-forced greedy parity on 0.5B, while `Q4_0` KV remains experimental due to unresolved small-model quantization drift even with rotation.

### 2. Low-VRAM Heterogeneous MoE Prefill (Legacy Patched Reference Engine — NOT Native Engine, `VERIFIED`)

> **Strict Separation Notice:** The historical MoE results below ran on the **temporary patched `llama.cpp` reference backend**, NOT on Zwaan's zero-`libllama` native engine (native `olmoe`/`gemma4` MoE execution now ships via Z4–Z8; `qwen4exp` remains `PARTIAL` pending `>=48 GB` RAM). They compare **P3 OFF (batch-major) vs. P3 ON (layer-major)** on the **same patched reference binary**, and are **not** a comparison against vanilla upstream `llama.cpp`. Raw ledger: [`g0-paired-verification.md`](docs/measurements/g0-correctness-and-safety/g0-paired-verification.md).

| Model & Config (4 GB VRAM) | Cache State | P3 OFF (Batch-Major) | P3 ON (Layer-Major Auto) | Warm Decode | Peak VRAM | Parity |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Gemma-4-26B` `Q4_0`, `32K Q8_0` KV, `7,466p` | Warm | `115.52 s` (`64.7 tok/s`) | **`10.44 s`** (`715.7 tok/s`, **`11.07×`**) | `19.76–20.97 tok/s` | `2,924 MiB` | `5/5` hash match |
| `Qwen4-35B-A3B` `Q4_K_M`, `16K Q8_0` GPU KV, `7,390p` | Warm | `59.17 s` (`125.0 tok/s`) | **`21.62 s`**\* (`342.0 tok/s`, **`2.74×`**) | `18.52–19.66 tok/s` | `3,594 MiB` | `7/7` hash match |
| `Qwen4-35B-A3B` `Q4_K_M`, `16K Q8_0` GPU KV, `7,390p` | **Cold** | `78.23 s` (`94.5 tok/s`) | **`42.23 s`** (`175.1 tok/s`, **`1.85×`**) | `21.10 tok/s` | `3,594 MiB` | Exact match |

*\*1 of 3 warm Qwen4 P3 trials hit a `35.62 s` outlier due to a desktop swap event (`+445.9 MiB` swap delta); Qwen4 P3 stays opt-in until tight-RAM stress validation completes.*

## Architecture

```mermaid
flowchart TD
    subgraph Consumers["Consumer Interfaces"]
        CLI["zwaan CLI"]
        DAEMON["zwaand Daemon (OpenAI /v1/* + SSE)"]
        PY["zwaan Python SDK (stdlib-only)"]
        CABI["C99 Public ABI (include/zwaan_engine.h)"]
    end

    subgraph ControlPlane["Rust Control Plane (rust/)"]
        HW["Hardware Discovery (PCI dedup, VRAM/RAM/PSI/cgroup)"]
        PLAN["Execution & Memory Planner"]
        FFI["Safe RAII FFI Bridge (Send + !Sync)"]
        HW --> PLAN --> FFI
    end

    subgraph NativeEngine["Zwaan Native Engine (ZERO libllama / libmtmd / liburing)"]
        NABI["libzwaan_native_engine (47 frozen C ABI v1 symbols)"]
        NEXT["libzwaan_native_ext (57 optional C ABI symbols)"]
        NRT["libzwaan_native_runtime (Graph, KV, Tokenizer, Spec/Engram)"]
        NCORE["libzwaan_native_core (GGUF Loader, BufferPool, Residency)"]
        NEXT -.-> NABI
        NABI --> NRT --> NCORE
    end

    subgraph Reference["Temporary Reference Adapter"]
        REF["libzwaan_engine.so / llama-server (Transition Oracle)"]
    end

    subgraph Substrate["Swappable Compute Substrate"]
        GGML["libggml (CUDA / CPU / Vulkan / HIP)"]
    end

    CLI --> ControlPlane
    DAEMON --> ControlPlane
    PY --> DAEMON
    CABI --> NABI
    FFI -->|"--engine-backend native"| NABI
    FFI -.->|"--engine-backend reference"| REF
    NRT --> GGML
    NCORE --> GGML
    REF --> GGML
```

See [Architecture Overview](docs/architecture/overview.md) and [Memory Planning](docs/architecture/memory-planning.md).

## Native vs. Reference Execution

Execution **transport** (`--engine subprocess|inprocess`) and engine **implementation** (`--engine-backend reference|native`) are strictly orthogonal:

| Mode | Flags | `libllama` Used? | Intended Role |
| --- | --- | --- | --- |
| **Native In-Process** *(current default)* | `--engine inprocess --engine-backend native` | **No** (verified by `readelf`/`ldd`/`nm`) | Independent Zwaan runtime (9 real-model families verified, `qwen4exp` partial, 12 synthetic families; see [Supported Architectures](#supported-architectures)) |
| **Reference In-Process** *(opt-in)* | `--engine inprocess --engine-backend reference` | Yes (`libzwaan_engine.so`) | Direct C ABI transition path & differential oracle |
| **Reference Subprocess** *(opt-in legacy)* | `--engine subprocess --engine-backend reference` | Yes (`llama-server`) | Legacy subprocess adapter (`event: token` emits `{"text": ...}`; in-process native emits `{"content": d, "text": d}` since `0e3a4e3`) |

## Benchmark Methodology

- Cold (dropped page cache) and warm (RAM-resident page cache) trials are always run and reported separately.
- Multi-trial runs report median, range, and outliers (outliers are never silently discarded).
- Numerical correctness (layer-level diff, KV state comparison, output hash, and tokenizer parity) gates every performance claim.
- Details: [Benchmark Methodology](docs/benchmarks/methodology.md) and [`docs/measurements/`](docs/measurements/README.md).

## Installation and Development

See [Building from Source](docs/installation/building-from-source.md) for:
- Native-only builds (`-DZWAAN_BUILD_REFERENCE=OFF`, zero `libllama` required)
- Temporary reference backend builds (`llama.cpp` pinned revision `1579b02545274244eb159d204218d8dfab37baf0`)
- Rust control plane & Python SDK editable installs (`pip install -e .`)
- Running tests: [Testing Guide](docs/development/testing.md)

## Documentation

- **Z10-B Guides:** [Architecture & Adaptive Control (`D-02/D-10/D-11`)](docs/guides/architecture-and-adaptive-control.md) · [CLI, Python, C99 ABI & HTTP](docs/guides/cli-python-http-reference.md) · [Config & Troubleshooting](docs/guides/config-and-troubleshooting.md) · [Matrices & `NOT_TESTED`](docs/guides/matrices-and-limitations.md) · [Benchmarks, Security & Provenance](docs/guides/benchmarks-security-and-contributing.md)
- **Getting Started & Install:** [Quickstart Guide](docs/getting-started/quickstart.md) · [Troubleshooting](docs/getting-started/troubleshooting.md) · [Building from Source](docs/installation/building-from-source.md) · [Windows](docs/installation/windows.md) · [macOS](docs/installation/macos.md)
- **Deep Specs & Governance:** [Z8 Capability Matrix](docs/architecture/z8-capability-matrix.md) · [Z8 Format/Quant Contract](docs/architecture/z8-format-quant-contract.md) · [Public C99 ABI](docs/api/c-abi.md) · [`nootxlm` Protocol](docs/benchmarks/nootxlm-matched-comparison-protocol.md) · [Z10-B Security & Provenance](docs/security/b5-security-provenance-report.md) · [Z10-B Roadmap](docs/plans/z10a-z10b-implementation-roadmap.md) · [B.8 RC Readiness](docs/plans/z10b-release-readiness.md)
- **Policies, Drafts & History:** [Migration from ARGUS](docs/development/migration-from-argus.md) · [v0.1.1-alpha.1 Notes](docs/releases/v0.1.1-alpha.1.md) · [v0.1.0-beta.6 Notes](docs/releases/v0.1.0-beta.6.md) · [v0.1.0-beta.5 Notes](docs/releases/v0.1.0-beta.5.md) · [v0.1.0 Release Draft *(not published)*](docs/releases/v0.1.0-draft.md) · [Z10-F Documentation Audit](docs/plans/z10f-documentation-audit.md) · [AI Policy](AI_POLICY.md) · [Coding Agent Guide](AGENTS.md) · [Security](SECURITY.md)

*Observed-vs-enforced safety caveat (`D-11`):* "A sampled measurement is not proof that a resource floor was continuously maintained."

## Roadmap

- **G0–G3 (Completed):** Correctness/safety gates, backend-independent C99 ABI, native GGUF loader & buffer pool, first zero-`libllama` native inference on Qwen2 dense (`F16`/`Q4_0`/`Q4_K_M`).
- **G3-P (Completed):** Single-split pure-GPU decode, pinned async staging, GPU-side greedy argmax + lazy logits, Walsh-Hadamard quantized KV rotation, and pressure-gated page-cache reclaim (`+4.3%` to `+11.5%` decode vs. vanilla `1579b02`, `19/19` parity on `Qwen2.5-0.5B-Instruct`; see [`G3P_FINAL_REPORT.md`](docs/measurements/g3p-perf-sprint/G3P_FINAL_REPORT.md)).
- **Z3 (`v0.1.0-alpha.5`, Completed, independently audited):** Continuous batching and adaptive request scheduler (`zwaan_core::scheduler`, 8-state lifecycle, generation-safe `SeqSlot`, chunked prefill, mixed/staged batching, bounded output buffers, per-request cancellation), additive read-only `zwaan_context_get_exec_stats` (`47` C ABI v1 symbols), and teacher-forced batch-order verification across CPU, SM 8.6, and SM 7.5 (`0` Z3-vs-`alpha.4` mismatches). See [`docs/releases/v0.1.0-alpha.5.md`](docs/releases/v0.1.0-alpha.5.md) for documented limitations (GGML FA FP16 accumulation `#35`, MMQ `initcheck` `#36`, long-prompt/staggered trade-offs).
- **Z4.1–Z4.3b (`v0.1.0-beta.1`, Completed & Published):** Multi-architecture native graphs (`qwen2`, `qwen3`, `llama`, `gemma3`, `olmoe`, `gemma4` dense/MoE), hybrid DeltaNet/HC/QSA/PLE recurrent state (`qwen35`, `qwen4exp`), heterogeneous PagedKV (`#52`), and opt-in layer-major MoE streaming. See [`docs/releases/v0.1.0-beta.1.md`](docs/releases/v0.1.0-beta.1.md) and [`docs/architecture/z4-architecture-matrix.md`](docs/architecture/z4-architecture-matrix.md).
- **Z4.4 (`v0.1.0-beta.2`, Completed & Audited):** Native Windows x86_64 CPU/CUDA 12.8 support, automated Windows CI & portable ZIP release pipelines, isolated `win-v1` CUDA cache identity (including `build_windows_cuda.cmd`), release tag/version consistency checks, teacher-forced parity & margin reporting, GPU-impact classifier, and maintainer validation harness. Tracked in `#64` (related `#42`). See [`docs/releases/v0.1.0-beta.2.md`](docs/releases/v0.1.0-beta.2.md).
- **Z4.5 (`v0.1.0-beta.3`, PR `#70`, `#67`):** Experimental macOS `arm64`/`x86_64` CPU runtime (hosted CI verified, `x86_64` bit-exact vs Linux GCC), experimental Metal integration (`MTL0` registry-name classification & Apple Silicon `integrated_uma` foundation; GPU inference `NOT_TESTED` on physical Macs), unsigned/un-notarized three-platform release automation, privacy-safe `validate-macos.sh` community harness, and scoped follow-ups (`#46`, `#68` Gap 2, `#69` L1/L3/L5). See [`docs/releases/v0.1.0-beta.3.md`](docs/releases/v0.1.0-beta.3.md) and [`docs/architecture/macos-compatibility-matrix.md`](docs/architecture/macos-compatibility-matrix.md).
- **Z5 (`v0.1.0-beta.4`, PR `#74`, `#29`):** Adaptive execution planner (`zwaan plan --adaptive`) with multi-threaded DDR probing, E1 GPU D2D recurrent shadow backups (`Qwen3.5-0.8B` SM 8.6 CUDA `13.5`: `8.10×` decode / `4.04×` prefill, `32/32` bit-exact), opt-in E2 (`ZWAAN_SCHED_OP_OFFLOAD=0`) and E4 (`ZWAAN_CPU_REPACK=1`, `Q4_0`/`Q4_K` only; `Q2_K` disabled), `#68` native `f16` KV default fix, `#48` CUDA cache `--require-provenance`, hybrid multi-seq migration rollback (`690/690`), and `#72` competitive study. See [`docs/releases/v0.1.0-beta.4.md`](docs/releases/v0.1.0-beta.4.md) and [`docs/measurements/z5-baseline-post-reboot/REPORT.md`](docs/measurements/z5-baseline-post-reboot/REPORT.md).
- **Z5.1 / Z5.2 (Completed on `main` post-`beta.4`):** Native-only transition (patched `llama.cpp` removed from production, GGUF/GGML retained), CUDA Graph error `910` offset bucketing (`#34`), live `zwaan doctor` (`#46`), native `zwaan bench --share` (`#40`), cross-platform CI hardening.
- **Z6 (`v0.1.0-beta.5`, PRs `#84`/`#89`/`#90`/`#91`/`#92`/`#95`/`#97`/`#98`/`#99`/`#100` @ `293fc970`):** Zero-patch persistent CPU thread pool (`poll=5`, zero `libgomp`), VRAM hot-expert cache & split-tier MoE decode, SWA ring KV, ISA probe & P-core affinity, MIT PR `#33386` `Q4_0` repack patch, storage-backed PLE & Qwen4 hybrid split decode, A2 repack reclaim & `initcheck` `280 -> 0`, dynamic safety-floor telemetry, and shared multi-candidate adaptive placement (`#96`). See [`docs/releases/v0.1.0-beta.5.md`](docs/releases/v0.1.0-beta.5.md) and [`docs/measurements/z6-final-report/REPORT.md`](docs/measurements/z6-final-report/REPORT.md).
- **Z7–Z10-B (`sprint/z10b-integrated` @ `61c1824`):** Integrated Z7.7 (`#110`/`#111`), Z9 (`#112`, synthetic multi-GPU/distributed foundations), Z8 (`#113`, 9 real families, `52/52` tokenizer exact, `n_cpu_moe`/`P3` C ABI, `prune_shared`), and Z10-B.1–B.6 (`132/132` CMake, `20/20` C++ suites, `216/0` Rust, `4/4` Stage 4 parity-neutral A/B/A, `D-11` Exp A/B `3/3 PASS`, Exp C `1/3` thermal-aborted `96°C` / `sw_d=0.0`, Exp D `#1/#2/#3/#4/#6 PASS` / `#5/#7 NOT_TESTED` / `#8 HARDWARE_BLOCKED`). See [`docs/measurements/z10b-validation/b6-integrated-final-report.md`](docs/measurements/z10b-validation/b6-integrated-final-report.md), [`docs/plans/z10a-z10b-implementation-roadmap.md`](docs/plans/z10a-z10b-implementation-roadmap.md), and [`docs/plans/z10b-release-readiness.md`](docs/plans/z10b-release-readiness.md).
- **ZAEF GLM Tier-B/C (`v0.1.1-alpha.1`, pre-release, opt-in experimental `default-OFF`):** Built on `v0.1.0-beta.6` (`4598e9d`) with unmodified upstream GGML `1579b02` (**`0` GGML patches**), frozen C99 ABI `v1` (`47/47` core + `57/57` optional ext symbols; `0`-byte ABI diff in `include/`), single fixed bipolar physical backing slab shared between `PagedKvCache` and `ExpertCache` (`backing_allocations: 2 -> 1`, enabled only via `enable_glm_elastic=true` or `ZWAAN_GLM_ELASTIC=1`), and fail-closed exclusions (multi-group EC, UMA, heterogeneous CPU-KV/GPU-EC, `z10f_hybrid`, `SpecTx`). **QST remains research-only `NO-GO` and is excluded from the engine.** On Tesla T4 (`sm_75`, CUDA `13.0.88`, engine `c58e508`): `compute-sanitizer` **`4/4`**, live GPU ownership **`218/218`**, canonical OpenMP-free ASan/LSan/UBSan **`6/6`**, 2-thread TSan **`0` warnings**, real `OLMoE-1B-7B-0924-Instruct-Q4_0` **`24/24` exact parity** (`EC->KV 2 MiB`, `KV->EC 864 MiB`, `6` mid-decode resizes). Honest trade-offs (no perf optimization claimed): `driver_vram_returned_bytes=0`, `+46.0 MiB` peak VRAM at `n_ctx=512, max_ec_slots=256`, `committed_tok_s` `28.30 -> 25.39` (`-10.3%`, `ITL p99 45.25 -> 170.34 ms`, `static_rebuilds 1 -> 5`). See [`docs/releases/v0.1.1-alpha.1.md`](docs/releases/v0.1.1-alpha.1.md).
- **Z10-Final (`v0.1.0-beta.6`, pre-release, `HEAD:engine = eabe6c3b`):** Unmodified upstream GGML `1579b02` (**`0` GGML patches**; interim `pr33386` removed in `f43162f`), **`47/47` frozen core C99 ABI + `57/57` optional `libzwaan_native_ext` ABI** (zero `libllama`/`libmtmd`/`libgomp`/`libpython`/`liburing`), **transactional `recreate_sched` & `gallocr` aliasing fix**, Gemma 4 per-layer FFN / double-wide MLP / looped bounds safety, full-row `ResultNorm (-1)` capture, attention mask dtype hardening, CPU-only repack offload guard + Z4K kernel call telemetry, and **default-OFF** speculative decoding (`ZWAAN_SPEC_MODE_OFF`), `ZWAAN_CPU_REPACK=off`, and `ExpertCacheMode::Off`. Colab Tesla T4 `SM 7.5` (`COLAB_INDEPENDENT_HW`, CUDA `13.0`, engine tree `de694bcb`; `eabe6c3b` adds only a 1-line macOS `static_cast<uint64_t>` in `zwaan_spec_mtp.cpp:624`): ASan/LSan/UBSan **`12/12`**, zero-suppression TSan **`8/8`**, Release GPU **`13/14`** (`test_zwaan_expert_cache_gpu` P2 `max_abs=3.1941` root-caused via 4-way probe to SM 7.5 CUDA-vs-CPU `Q4_0`: `gpu_ref_vs_cpu_ref=3.4550`, `ec_all_vs_gpu_ref` `48/48` argmax). Prior `6915ff8` SM 7.5 matched warm **medians** (`gen=64`, 3 warm trials): `Gemma-4-26B Q4_0` `21.36 / 20.86 tok/s` vs `llama.cpp 1579b02` `oo=0` `13.53 / 12.80`; `UD-Q4_K_M` `9.41 / 20.96 / 18.78`, `UD-IQ3_XXS` `13.29 / 15.43 / 11.49`, `UD-Q4_K_XL` `14.51 / 21.16 / 20.15`. See [`docs/releases/v0.1.0-beta.6.md`](docs/releases/v0.1.0-beta.6.md).

*Future Zwaan Labs ecosystem concepts* (not active repositories yet): `Feather` (quantization), `Wing` (hardware kernels), `Beak` (tokenization/sampling), `Nest` (model storage), `Flock` (distributed), `Pond` (benchmarking), `Glide` (serving), `Cygnet` (edge). Components will only be extracted if reuse and maintenance justify separation.

## Contributing

Contributions, hardware reports, and reproducible benchmarks are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md), [SUPPORT.md](SUPPORT.md), [ACCESSIBILITY.md](ACCESSIBILITY.md), [AI_POLICY.md](AI_POLICY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [GOVERNANCE.md](GOVERNANCE.md), the [Community Hardware Validation Program](docs/community/hardware-validation-program.md), and the [Community Standards & Moderation Checklist](docs/community/moderation-and-community-checklist.md). AI-assisted and AI-generated contributions are welcome under the same technical accountability and verification standards as human-written code (see [AI_POLICY.md](AI_POLICY.md)).

## Community & Discussions

Community discussions live on [GitHub Discussions](https://github.com/zwaan-labs/zwaan-inference/discussions):
[Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) ·
[Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) ·
[Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) ·
[Contributor Coordination](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/contributor-coordination) ·
[Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features) ·
[Roadmap](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/roadmap) ·
[Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a).

Published external discussions & write-ups (tracked in [`docs/community/outreach-tracker.md`](docs/community/outreach-tracker.md); `v0.1.0` announcement drafts remain unpublished pending `D-08` sign-off):
- **Reddit:** [r/LocalAIStack (26B MoE on 4 GB VRAM)](https://www.reddit.com/r/LocalAIStack/comments/1yux9vk/running_a_26b_moe_locally_with_just_4gb_vram/) · [r/LLMDevs (hardware-adaptive engine)](https://www.reddit.com/r/LLMDevs/comments/1yux9cq/building_a_hardwareadaptive_llm_inference_engine/) · [r/LocalLLM (26B MoE at 34 tok/s)](https://www.reddit.com/r/LocalLLM/comments/1yux5vo/running_a_26b_moe_at_34_toks_on_a_4gb_gpu/)
- **DEV Community:** [Adaptive inference lessons (26B MoE on 4 GB GPU)](https://dev.to/zwannfrederick/running-a-26b-moe-on-a-4gb-gpu-at-34-toks-what-building-zwaan-taught-me-about-adaptive-inference-3onm) · [Building on a 4 GB VRAM laptop](https://dev.to/zwannfrederick/building-an-open-source-llm-inference-engine-on-a-laptop-with-4-gb-of-vram-4fbn)
- **Hacker News:** [Item 51060326](https://news.ycombinator.com/item?id=51060326)
- **Hugging Face Forums:** [Reducing host memory usage by 47% (topic 194459)](https://discuss.huggingface.co/t/running-a-26b-moe-on-a-4gb-gpu-reducing-host-memory-usage-by-47-with-zwaan-inference/194459) · [Native engine on a 4 GB VRAM laptop (topic 194039)](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039)

## Acknowledgements

Zwaan Inference uses [GGML](https://github.com/ggml-org/ggml) as a reusable compute substrate (not execution-architecture authority — `D-10`) and retains [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) compatibility. [llama.cpp](https://github.com/ggml-org/llama.cpp) (`1579b02`) serves as an isolated differential correctness oracle. We also acknowledge: **`nootxlm`** (matched 6-session benchmark protocol + `D-11` sequence-condition hypothesis, controlled recovery experiment & observed-vs-enforced safety distinction), **Benny Labs** (`BENNY-9.3` expert-residency methodology), **Shifu / `project-zero`** (MIT study; GPL/LGPL `lut_mm` excluded), **`MrDiyaRoy`** (historical PR `#33386` MIT `Q4_0` repack base, removed in `f43162f`), and **`@Alias4D`** (Windows `beta.5` 32K `q4_0` feedback, `#96`). See [`NOTICE`](NOTICE) and [`THIRD_PARTY_LICENSES.txt`](THIRD_PARTY_LICENSES.txt).

## License

Licensed under the [Apache License 2.0](LICENSE). Core engine remains free and unrestricted (*Free Engine, Paid Expertise*).
