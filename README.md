<div align="center">

<img src="assets/branding/zwaan.png" width="144" alt="Zwaan Inference swan mascot">

# Zwaan Inference

**Hardware-adaptive LLM inference engine built with Rust, C++, and CUDA — native GGUF execution and heterogeneous memory management.**

[![CI](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/zwaan-labs/zwaan-inference?include_prereleases)](https://github.com/zwaan-labs/zwaan-inference/releases)
[![C99 ABI](https://img.shields.io/badge/C%20ABI-v1%20(zero%20libllama)-0a1633.svg)](include/zwaan_engine.h)

[Why Zwaan?](#why-zwaan) · [Performance](#performance-highlights) · [Quick Start](#quick-start) · [Support](#platform--model-support) · [Docs](#documentation) · [Releases](#releases--experimental-features) · [Türkçe](README_TR.md)

</div>

---

Zwaan Inference lets you run larger GGUF models on limited hardware by adapting placement and execution to the CPU, GPU, and memory actually available on your machine. It performs native inference directly over GGML without relying on `llama.cpp` (`libllama`) as the execution engine, pairing a Rust CLI and OpenAI-compatible daemon (`zwaan`, `zwaand`) with a C++17 runtime and a zero-dependency Python SDK. See [Architecture](docs/architecture/README.md) for C99 ABI, scheduler, and GGML substrate details. *Apache-2.0 core — zero telemetry.*

## Why Zwaan?

- **Hardware-aware memory planning:** Reads GPU topology (with PCI bus deduplication), VRAM, RAM, swap, cgroup limits, and Linux PSI before allocating memory. Plans that will not fit are rejected upfront with a reason instead of crashing mid-load.
- **Native execution without `libllama`:** Owns its C99 ABI, read-only GGUF v2/v3 loader, buffer pool, contiguous and opt-in paged KV cache, tokenizer, and scheduling lifecycle over unmodified GGML.
- **Built for constrained GPUs:** Targets 4–8 GB consumer GPUs alongside larger accelerators using lazy logits (`n_outputs = 1`), GPU greedy argmax, quantized KV rotation, and opt-in MoE caching and streaming modules.

## Performance Highlights

<p align="center">
  <img src="assets/branding/benchmark-overview.svg" alt="Zwaan Native vs Vanilla llama.cpp 1579b02 Decode Throughput and Peak VRAM chart">
</p>

Matched medians (`gen=64`; warm and cold runs labeled per row) comparing Zwaan's **native engine** (zero `libllama`) against unmodified upstream **`llama.cpp 1579b02`**:

| Hardware | Model & Quant | Context (`n_ctx/pp/gen`) | Zwaan Decode | Upstream `1579b02` | Peak VRAM (`1579b02` → Zwaan) |
| --- | --- | --- | ---: | ---: | ---: |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Gemma-4-26B` `Q4_0` | `2048 / 256 / 64` (warm, `n=3`) | **`20.86 tok/s`** | `12.80` (`oo=0`) / `14.27` (`oo=1`) | — |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Qwen4-35B-A3B` `UD-Q4_K_XL` | `8192 / 512 / 64` (warm, `n=3`) | **`20.15 tok/s`** | `14.33` (`oo=0`) / `15.76` (`oo=1`) | — |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_0` | `2048 / 256 / 64` (warm, `n=5`) | **`331.8 tok/s`** (`+11.5%` vs. `1579b02`) | `297.5 tok/s` | `676` → **`408 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (warm, `n=5`) | **`291.9 tok/s`** (`+9.5%` vs. `1579b02`) | `266.4 tok/s` | `718` → **`450 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (**cold**, `n=5`) | **`263.6 tok/s`** (`+3.8%` vs. `1579b02`) | `254.0 tok/s` | `718` → **`450 MiB`** |

**Scope, parity & trade-offs:** MoE rows cover Tesla T4 (`16 GB`, SM 7.5) vs. `llama.cpp 1579b02` (`oo=0`/`oo=1` = `--op-offload` off/on) with `64/64` exact cold-vs-warm parity on both shown configs; dense rows cover `Qwen2.5-0.5B-Instruct` on RTX 3050 Ti (`4 GB`, SM 8.6) vs. `1579b02` with exact greedy hash parity (`7/7` on the charted runs). None of these rows is a general speedup claim over `llama.cpp`. On `Qwen2.5-0.5B`, first-call warm prefill trails `1579b02` by `3.7%–11.9%` (`~4–14 ms` cuBLAS/VMM init), and cold prefill trails due to lazy CPU `token_embd` mmap faulting, while combined cold `load + TTFT` is `4.0%` lower than `1579b02` (`1,508.2` vs. `1,571.1 ms`). The `~268 MiB` VRAM drop comes from reserving `n_outputs = 1` logits instead of `n_ubatch = 512` and scales with `n_vocab`. Full tables, cold/warm splits, parity caveats, and historical patched-reference baselines live in [Performance & Benchmarks](docs/benchmarks/README.md).

## Quick Start

### Install on Linux `x86_64` (CPU / CUDA)

```bash
# CPU-only native wheel (zero libllama, zero libgomp, zero Python deps)
pip install "zwaan-inference==0.1.2"

# With disjoint CUDA 12.8 plugin (installs zwaan-inference-cuda==0.1.2 + NVIDIA CUDA 12 runtime wheels)
pip install "zwaan-inference[cuda]==0.1.2"

zwaan plan --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
zwaan chat --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --temp 0 --max-tokens 64 "Explain KV cache paging in 3 sentences."
```

### Python (`NativeEngine`) & OpenAI-Compatible Daemon (`zwaand`)

```python
from zwaan import NativeEngine, SamplingParams

with NativeEngine() as engine:
    with engine.load_model("/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf") as model:
        print(model.generate("Explain KV cache paging in 3 sentences:", max_tokens=64, sampling=SamplingParams(temperature=0.0)))
```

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

For Windows portable ZIPs, experimental macOS tarballs, or source builds, see [Getting Started](docs/getting-started/README.md) and [Installation](docs/installation/README.md).

## Platform & Model Support

| Tier | Platforms / Backends |
| --- | --- |
| **Physically Verified** | Linux `x86_64` CPU (AVX2/AVX-512), Linux NVIDIA CUDA — RTX 3050 Ti SM 8.6 *(Z10-F/`v0.1.1-alpha.1` not re-run locally)* and Tesla T4 SM 7.5 *(Colab CUDA `13.0`)*; Windows `x86_64` CPU & SM 8.6 *(historical `v0.1.0-beta.2`, `Qwen2.5-0.5B` only)* |
| **Hosted CI** | Windows `x86_64` CPU, macOS `arm64` CPU, macOS `x86_64` CPU *(no physical hardware sign-off)* |
| **Compile-Only** | Windows `x86_64` CUDA 12.8 ZIP, macOS `arm64`/`x86_64` Metal, Linux CUDA L4 (SM 8.9) & A100 (SM 8.0), AMD ROCm/HIP |
| **Experimental** | Intel Vulkan UMA (discovery verified), unsigned macOS `.tar.gz`, synthetic multi-GPU & distributed |
| **Unsupported** | Linux ARM64 prebuilt wheels, Windows/macOS PyPI wheels, NVIDIA Blackwell (SM 10.0/12.0), physical multi-GPU |

**Architecture registry vs. verified models:** [`compatibility-registry.json`](docs/architecture/compatibility-registry.json) tracks **`159` entries** (`45` `VERIFIED_REAL_MODEL`, `112` `VERIFIED_SYNTHETIC`, `2` `PARTIAL` [`gemma4-moe`, `plamo2`]). Do not confuse registry entries with physically tested checkpoints: **`56` real-model checkpoint records** span `45` CPU, `43` SM 7.5, and `7` SM 8.6 architectures (`metal`/`rocm`/`vulkan` are `HARDWARE_BLOCKED`). Experimental and research-only `NO-GO` features (such as GLM Tier-B/C and QST) are listed separately under [Releases & Experimental Features](#releases--experimental-features). See [Hardware & Model Compatibility](docs/hardware/README.md) and [compatibility.md](docs/hardware/compatibility.md).

## Documentation

Start at the **[Documentation Hub (`docs/README.md`)](docs/README.md)**:

| Area | Link | Area | Link |
| --- | --- | --- | --- |
| Getting Started | [docs/getting-started/](docs/getting-started/README.md) | Deployment | [docs/deployment/](docs/deployment/README.md) |
| Architecture | [docs/architecture/](docs/architecture/README.md) | Development & Contributing | [docs/development/](docs/development/README.md) |
| Performance & Benchmarks | [docs/benchmarks/](docs/benchmarks/README.md) | Research & ZAEF | [docs/research/](docs/research/README.md) |
| Hardware & Compatibility | [docs/hardware/](docs/hardware/README.md) | Release Notes | [docs/releases/](docs/releases/README.md) |
| Configuration | [docs/configuration/](docs/configuration/README.md) | Roadmap | [docs/roadmap/](docs/roadmap/README.md) |
| API Reference | [docs/api/](docs/api/README.md) | Component READMEs | [`engine/`](engine/README.md) · [`rust/`](rust/README.md) · [`zwaan/`](zwaan/README.md) · [`include/`](include/README.md) · [`tests/`](tests/README.md) · [`scripts/`](scripts/README.md) |

## Releases & Experimental Features

- **Latest stable release:** [`v0.1.2`](docs/releases/v0.1.2.md) — Rust-first control plane + native C++/CUDA engine over unmodified GGML `1579b02` (`0` patches, frozen C99 ABI v1 `47+57`). Measured Tesla T4 gains (`OLMoE` `+2.76%` decode, `Qwen4-35B 2K` default `ov=0` `15.92 tok/s` vs `9.20` base; opt-in `ov=1` `24.69 tok/s`, default-OFF) alongside disclosed limitations (`~3.10x` 16K prefill gap vs `llama.cpp`, `+5.3 GiB` host RAM on `oo_pp=1` 16K). Full history: [Release Notes](docs/releases/README.md) · [CHANGELOG.md](CHANGELOG.md) · [Roadmap](docs/roadmap/README.md).
- **Opt-in experimental (default-OFF):**
  - **GLM Tier-B/C Elastic Memory ([ZAEF](docs/research/zaef/README.md)):** Enable with `enable_glm_elastic=true` or `ZWAAN_GLM_ELASTIC=1`. Verified on Tesla T4 only; carries disclosed trade-offs (`driver_vram_returned_bytes = 0`, `+46.0 MiB` peak VRAM at `n_ctx=512`, `-10.3%` committed tok/s on the OLMoE probe). No performance optimization is claimed.
  - **Other opt-in controls (default-OFF):** MoE expert cache (`ZWAAN_EXPERT_CACHE_MODE=lfu|static`), adaptive speculative decoding (opt-in via the optional C extension ABI in [`include/zwaan_spec.h`](include/zwaan_spec.h) using `ZWAAN_SPEC_MODE_AUTO` or `ZWAAN_SPEC_MODE_FORCE`), `ZWAAN_CPU_REPACK`, `Q4_0` KV cache, and `ZWAAN_ENABLE_IO_URING`. See [Configuration](docs/configuration/README.md).
- **Research-only / excluded (`NO-GO`):** **QST (Split-Tier Co-Execution)** stays research-only and is not compiled into the engine due to a confirmed CUDA `Q8_1` / CPU `Q8_K` mismatch.

## Community, Contributing & License

- **Discussions:** [Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) · [Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) · [Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) · [Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a) · [Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features)
- **Contribute & Policies:** [CONTRIBUTING.md](CONTRIBUTING.md) · [SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [AI_POLICY.md](AI_POLICY.md) · [GOVERNANCE.md](GOVERNANCE.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [ACCESSIBILITY.md](ACCESSIBILITY.md) · [Hardware Validation Program](docs/community/hardware-validation-program.md)
- **Acknowledgements:** Uses [GGML](https://github.com/ggml-org/ggml) as a compute substrate and retains [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) compatibility; [llama.cpp](https://github.com/ggml-org/llama.cpp) (`1579b02`) serves as an isolated differential oracle. Thanks to `nootxlm`, Benny Labs, Shifu (`project-zero`), `MrDiyaRoy`, and `@Alias4D` — see [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).
- **License:** [Apache License 2.0](LICENSE) (*Free Engine, Paid Expertise*).
