<div align="center">

<img src="https://raw.githubusercontent.com/zwaan-labs/zwaan-inference/main/assets/branding/zwaan.png" width="144" alt="Zwaan Inference swan mascot">

# Zwaan Inference (`zwaan-inference`)

**Hardware-adaptive LLM inference engine built with Rust, C++, and CUDA — native GGUF execution and heterogeneous memory management.**

[![CI](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/zwaan-labs/zwaan-inference/blob/main/LICENSE)
[![C99 ABI](https://img.shields.io/badge/C%20ABI-v1%20(zero%20libllama)-0a1633.svg)](https://github.com/zwaan-labs/zwaan-inference/blob/main/include/zwaan_engine.h)

[GitHub Repository](https://github.com/zwaan-labs/zwaan-inference) · [Benchmarks](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/benchmarks/README.md) · [Building from Source](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/installation/building-from-source.md) · [Hardware Matrix](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/hardware/compatibility.md) · [Release Notes](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/releases/v0.1.1-alpha.1.md)

</div>

---

Zwaan Inference lets you run larger GGUF models on limited hardware by adapting placement and execution to the CPU, GPU, and memory actually available on your machine. It performs native inference directly over unmodified GGML without relying on `llama.cpp` (`libllama`) as the execution engine, pairing a Rust CLI and OpenAI-compatible daemon (`zwaan`, `zwaand`) with a C++17 runtime and a zero-dependency Python SDK. See [Architecture](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/architecture/README.md) for C99 ABI, scheduler, and GGML substrate details. *Apache-2.0 core — zero telemetry.*

<p align="center">
  <img src="https://raw.githubusercontent.com/zwaan-labs/zwaan-inference/main/assets/branding/benchmark-overview.svg" alt="Zwaan Native vs Vanilla llama.cpp 1579b02 Decode Throughput and Peak VRAM chart">
</p>

## Performance Highlights

Matched medians (`gen=64`; warm and cold runs labeled per row) comparing Zwaan's **native engine** (zero `libllama`) against unmodified upstream **`llama.cpp 1579b02`**:

| Hardware | Model & Quant | Context (`n_ctx/pp/gen`) | Zwaan Decode | Upstream `1579b02` | Peak VRAM (`1579b02` → Zwaan) |
| --- | --- | --- | ---: | ---: | ---: |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Gemma-4-26B` `Q4_0` | `2048 / 256 / 64` (warm, `n=3`) | **`20.86 tok/s`** | `12.80` (`oo=0`) / `14.27` (`oo=1`) | — |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Qwen4-35B-A3B` `UD-Q4_K_XL` | `8192 / 512 / 64` (warm, `n=3`) | **`20.15 tok/s`** | `14.33` (`oo=0`) / `15.76` (`oo=1`) | — |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_0` | `2048 / 256 / 64` (warm, `n=5`) | **`331.8 tok/s`** (`+11.5%` vs. `1579b02`) | `297.5 tok/s` | `676` → **`408 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (warm, `n=5`) | **`291.9 tok/s`** (`+9.5%` vs. `1579b02`) | `266.4 tok/s` | `718` → **`450 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (**cold**, `n=5`) | **`263.6 tok/s`** (`+3.8%` vs. `1579b02`) | `254.0 tok/s` | `718` → **`450 MiB`** |

**Scope, parity & trade-offs:** MoE rows cover Tesla T4 (`16 GB`, SM 7.5) vs. `llama.cpp 1579b02` (`oo=0`/`oo=1` = `--op-offload` off/on) with `64/64` exact cold-vs-warm parity on both shown configs; dense rows cover `Qwen2.5-0.5B-Instruct` on RTX 3050 Ti (`4 GB`, SM 8.6) vs. `1579b02` with exact greedy hash parity (`7/7` on the charted runs). None of these rows is a general speedup claim over `llama.cpp`. On `Qwen2.5-0.5B`, first-call warm prefill trails `1579b02` by `3.7%–11.9%` (`~4–14 ms` cuBLAS/VMM init), and cold prefill trails (`1,860.3` vs. `3,307.5 tok/s`) due to lazy CPU `token_embd` mmap faulting, while combined cold `load + TTFT` is `4.0%` lower than `1579b02` (`1,508.2` vs. `1,571.1 ms`). The `~268 MiB` VRAM drop comes from reserving `n_outputs = 1` logits instead of `n_ubatch = 512` and scales with `(n_ubatch - 1) × n_vocab × 4 B`. Copying full `608 KiB` logits every token narrows decode gain on `Q4_0` to `+5.4%` (`312.4` vs. `296.4 tok/s`). Full tables live in [Performance & Benchmarks](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/benchmarks/README.md).

## Platform & Distribution Scope (`v0.1.1-alpha.1`)

| Target Platform | `pip install` / Download Behavior | Verification & Scope |
| --- | --- | --- |
| **Linux `x86_64` (CPU — PyPI default wheel)** | `pip install --pre "zwaan-inference==0.1.1a1"` (`manylinux_2_28_x86_64`, zero `libllama`, zero `libgomp`) | Built with `-DGGML_OPENMP=OFF` and `GGML_CPU_ALL_VARIANTS=ON`. Bundles `libzwaan_native_{core,runtime,engine}.so.1`, `libggml` CPU variants, `zwaan`, `zwaand`, and `ZwaanClient` |
| **Linux `x86_64` (NVIDIA CUDA — disjoint plugin)** | `pip install --pre "zwaan-inference[cuda]==0.1.1a1"` (installs `zwaan-inference-cuda==0.1.1a1` + `nvidia-cuda-runtime-cu12` / `nvidia-cublas-cu12`) | Requires a CUDA 12–compatible NVIDIA host driver. Release plugin builds against CUDA `12.8` (`zwaan_cuda/_lib/libggml-cuda.so`, zero file overlap, zero bundled NVIDIA binaries); Colab physical validation ran CUDA `13.0` |
| **Windows `x86_64` (CPU & CUDA 12.8 portable ZIPs)** | Download from [GitHub Releases](https://github.com/zwaan-labs/zwaan-inference/releases/tag/v0.1.1-alpha.1) (no Windows PyPI wheels) | CPU verified on hosted CI only; CUDA 12.8 ZIP is compile-only CI. Prior `v0.1.0-beta.2` physical test covered SM 8.6 + `Qwen2.5-0.5B Q4_0` only. Requires external NVIDIA driver, VC++ redistributable, and CUDA 12.8 runtime DLLs |
| **macOS `arm64` & `x86_64` (Experimental portable `.tar.gz`)** | Download from [GitHub Releases](https://github.com/zwaan-labs/zwaan-inference/releases/tag/v0.1.1-alpha.1) (no macOS PyPI wheels) | Unsigned, un-notarized `-cpu.tar.gz` (hosted CI CPU only, physical Mac untested) and `-metal.tar.gz` (compile-only / untested) |
| **Unsupported hardware / prebuilt targets** | Linux ARM64 prebuilt wheels, Windows/macOS PyPI wheels, NVIDIA Blackwell (SM 10.0/12.0), physical multi-GPU | Source distribution installs pure-Python `ZwaanClient` SDK only on unsupported wheel platforms; ROCm/HIP is compile-only |

## Quick Usage

### 1. Direct In-Process Native Inference in Python (Linux `x86_64`, Zero `libllama`)

```python
from zwaan import NativeEngine, SamplingParams

with NativeEngine() as engine:
    with engine.load_model("/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf") as model:
        print(
            model.generate(
                "Explain KV cache paging in one sentence:",
                max_tokens=64,
                sampling=SamplingParams(temperature=0.0),
            )
        )
```

### 2. Bundled CLI & OpenAI-Compatible Daemon (`zwaan`, `zwaand`)

```bash
zwaan --version
zwaan plan --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
zwaan chat --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --temp 0 --max-tokens 64 "Explain KV cache paging in one sentence."
```

Or start the local OpenAI-compatible daemon and connect with the stdlib-only HTTP/SSE client:

```bash
zwaan start --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --num-ctx 2048 --port 8090 --wait
```

```python
from zwaan import ZwaanClient

client = ZwaanClient("http://127.0.0.1:8090")
for ev in client.chat_stream([{"role": "user", "content": "Hello!"}], temperature=0.0):
    if ev.event == "token":
        print(ev.data["content"], end="", flush=True)
```

## Model Coverage, Opt-In Features & Limitations

- **Architecture registry vs. verified models:** [`compatibility-registry.json`](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/architecture/compatibility-registry.json) tracks **`159` entries** (`45` `VERIFIED_REAL_MODEL`, `112` `VERIFIED_SYNTHETIC`, `2` `PARTIAL` [`gemma4-moe`, `plamo2`], `0` `UNSUPPORTED` overall). Physically recorded real-model checkpoints span **`56` records** across `45` CPU, `43` SM 7.5, and `7` SM 8.6 architectures (`metal`/`rocm`/`vulkan` are `HARDWARE_BLOCKED`). See [Hardware & Model Compatibility](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/hardware/compatibility.md).
- **Unmodified GGML (`0` patches):** Builds directly over unmodified upstream GGML `1579b02` with zero `libllama` and zero `libgomp` runtime dependencies.
- **Opt-in experimental (default-OFF):**
  - **GLM Tier-B/C Elastic Memory ([ZAEF](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/research/zaef/README.md)):** Enable with `enable_glm_elastic=true` or `ZWAAN_GLM_ELASTIC=1`. Physically verified on Tesla T4 only; carries disclosed trade-offs (`driver_vram_returned_bytes = 0`, `+46.0 MiB` peak VRAM at `n_ctx=512`, `-10.3%` committed tok/s on the OLMoE probe). No performance gain is claimed.
  - **Other opt-in controls:** MoE expert cache (`ZWAAN_EXPERT_CACHE_MODE=lfu|static`), adaptive speculative decoding (via the optional C extension ABI in [`include/zwaan_spec.h`](https://github.com/zwaan-labs/zwaan-inference/blob/main/include/zwaan_spec.h) using `ZWAAN_SPEC_MODE_AUTO` or `ZWAAN_SPEC_MODE_FORCE`), `ZWAAN_CPU_REPACK`, `Q4_0` KV cache (`f16` is default; `Q4_0` KV measured `PPL 774.173`, `KL=3.7120`, `Top-1=1/9` on `qwen2.5-q4_k_m` SM 8.6), and `ZWAAN_ENABLE_IO_URING`. See [Configuration](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/configuration/README.md).
- **Research-only / excluded (`NO-GO`):** **QST (Split-Tier Co-Execution)** is not compiled into the engine due to a confirmed CUDA `Q8_1` / CPU `Q8_K` mismatch.
- **Zero automatic telemetry:** Zwaan never phones home. Run `zwaan bench --share --hardware-only --markdown` to inspect an anonymized report locally and post it manually to [Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports).

## License & Third-Party Attribution

Zwaan Inference is licensed under the [Apache License 2.0](https://github.com/zwaan-labs/zwaan-inference/blob/main/LICENSE) (*Free Engine, Paid Expertise*). Prebuilt Linux `x86_64` wheels bundle GGML under the MIT License; see [THIRD_PARTY_LICENSES.txt](https://github.com/zwaan-labs/zwaan-inference/blob/main/THIRD_PARTY_LICENSES.txt).
