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

Zwaan Inference runs GGUF models natively with **zero `libllama` and zero `libgomp` dependencies** over unmodified upstream GGML `1579b02` (`0` GGML patches). It pairs a **Rust control plane** (`zwaan` CLI, `zwaand` OpenAI-compatible daemon, Z3 continuous-batching scheduler) with a **C++17 execution engine** behind a frozen **C99 ABI v1** (`47` core symbols + `57` optional extension symbols) and a **stdlib-only Python SDK**. *Apache-2.0 core — zero telemetry.*

## Why Zwaan?

- **Dynamic hardware-aware planning:** Probes GPU topology (with PCI bus deduplication), VRAM, RAM, swap, cgroup limits, and Linux PSI before allocating memory, rejecting impossible plans explicitly instead of crashing mid-load.
- **Native execution control:** Owns its C99 ABI, read-only GGUF v2/v3 loader, buffer pool, contiguous and opt-in paged KV cache, tokenizer, and scheduling lifecycle over GGML as a swappable compute substrate.
- **Low-VRAM heterogeneous memory:** Targets consumer 4–8 GB GPUs alongside larger accelerators with lazy logits (`n_outputs = 1`), GPU greedy argmax, quantized KV rotation, and opt-in MoE caching and streaming modules.

## Performance Highlights

<p align="center">
  <img src="assets/branding/benchmark-overview.svg" alt="Zwaan Native vs Vanilla llama.cpp 1579b02 Decode Throughput and Peak VRAM chart">
</p>

Matched warm medians (`gen=64`) on the **native engine** (zero `libllama`) vs. unmodified upstream **`llama.cpp 1579b02`**:

| Hardware | Model & Quant | Context (`n_ctx/pp/gen`) | Zwaan Decode | Upstream `1579b02` | Peak VRAM (Van → Zwaan) |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_0` | `2048 / 256 / 64` (warm, `n=5`) | **`331.8 tok/s`** | `297.5 tok/s` (`+11.5%`) | `676` → **`408 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (warm, `n=5`) | **`291.9 tok/s`** | `266.4 tok/s` (`+9.5%`) | `718` → **`450 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (**cold**, `n=5`) | **`263.6 tok/s`** | `254.0 tok/s` (`+3.8%`) | `718` → **`450 MiB`** |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Gemma-4-26B` `Q4_0` | `2048 / 256 / 64` (warm, `n=3`) | **`20.86 tok/s`** | `12.80` (`oo=0`) / `14.27` (`oo=1`) | — |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Qwen4-35B-A3B` `UD-Q4_K_XL` | `8192 / 512 / 64` (warm, `n=3`) | **`20.15 tok/s`** | `14.33` (`oo=0`) / `15.76` (`oo=1`) | — |

**Scope & trade-offs:** Dense results cover `Qwen2.5-0.5B-Instruct` on RTX 3050 Ti vs. `1579b02` only — not a general claim over `llama.cpp`. First-call warm prefill trails vanilla by `3.7%–11.9%` (`~4–14 ms` cuBLAS/VMM init); cold prefill trails due to lazy CPU `token_embd` mmap faulting (combined cold `load + TTFT` is `-4.0%` faster). The `~268 MiB` VRAM delta stems from reserving `n_outputs = 1` logits instead of `n_ubatch = 512` and scales with `n_vocab`. Full tables, cold/warm splits, parity caveats, and historical patched-reference results live in [Performance & Benchmarks](docs/benchmarks/README.md).

## Quick Start

### Install on Linux `x86_64` (CPU / CUDA)

```bash
# CPU-only native wheel (zero libllama, zero libgomp, zero Python deps)
pip install --pre "zwaan-inference==0.1.1a1"

# With disjoint CUDA 12.8 backend plugin (requires system CUDA 12.8 runtime or nvidia-*-cu12)
pip install --pre "zwaan-inference[cuda]==0.1.1a1"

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
| **Experimental** | Intel Vulkan UMA (discovery verified), unsigned macOS `.tar.gz`, opt-in GLM Tier-B/C, synthetic multi-GPU & distributed |
| **Unsupported** | Linux ARM64 prebuilt wheels, Windows/macOS PyPI wheels, NVIDIA Blackwell (SM 10.0/12.0), physical multi-GPU, QST |

**Architecture registry vs. verified models:** [`compatibility-registry.json`](docs/architecture/compatibility-registry.json) tracks **`159` entries** (`45` `VERIFIED_REAL_MODEL`, `112` `VERIFIED_SYNTHETIC`, `2` `PARTIAL` [`gemma4-moe`, `plamo2`]). Do not confuse registry entries with physically tested checkpoints: **`56` real-model checkpoint records** span `45` CPU, `43` SM 7.5, and `7` SM 8.6 architectures (`metal`/`rocm`/`vulkan` are `HARDWARE_BLOCKED`). See [Hardware & Model Compatibility](docs/hardware/README.md) and [compatibility.md](docs/hardware/compatibility.md).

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

- **Latest pre-release:** [`v0.1.1-alpha.1`](docs/releases/v0.1.1-alpha.1.md) — built on [`v0.1.0-beta.6`](docs/releases/v0.1.0-beta.6.md) (`0` GGML patches, frozen C99 ABI v1). Full history: [Release Notes](docs/releases/README.md) · [CHANGELOG.md](CHANGELOG.md) · [Roadmap](docs/roadmap/README.md).
- **Opt-in experimental (default-OFF):**
  - **GLM Tier-B/C Elastic Memory ([ZAEF](docs/research/zaef/README.md)):** Enable with `enable_glm_elastic=true` or `ZWAAN_GLM_ELASTIC=1`. Verified on Tesla T4 only; carries disclosed trade-offs (`driver_vram_returned_bytes = 0`, `+46.0 MiB` peak VRAM at `n_ctx=512`, `-10.3%` committed tok/s on the OLMoE probe). No performance optimization is claimed.
  - **Other opt-in flags:** Adaptive speculative decoding (`ZWAAN_SPEC_MODE_OFF`), `ExpertCacheMode::Off`, `ZWAAN_CPU_REPACK`, `Q4_0` KV cache, and `ZWAAN_ENABLE_IO_URING`. See [Configuration](docs/configuration/README.md).
- **Excluded research (`NO-GO`):** **QST (Split-Tier Co-Execution)** stays research-only and is not compiled into the engine due to a confirmed CUDA `Q8_1` / CPU `Q8_K` seam.

## Community, Contributing & License

- **Discussions:** [Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) · [Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) · [Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) · [Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a) · [Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features)
- **Contribute & Policies:** [CONTRIBUTING.md](CONTRIBUTING.md) · [SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [AI_POLICY.md](AI_POLICY.md) · [GOVERNANCE.md](GOVERNANCE.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [ACCESSIBILITY.md](ACCESSIBILITY.md) · [Hardware Validation Program](docs/community/hardware-validation-program.md)
- **Acknowledgements:** Uses [GGML](https://github.com/ggml-org/ggml) as a compute substrate and retains [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) compatibility; [llama.cpp](https://github.com/ggml-org/llama.cpp) (`1579b02`) serves as an isolated differential oracle. Thanks to `nootxlm`, Benny Labs, Shifu (`project-zero`), `MrDiyaRoy`, and `@Alias4D` — see [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).
- **License:** [Apache License 2.0](LICENSE) (*Free Engine, Paid Expertise*).
