<div align="center">

<img src="https://raw.githubusercontent.com/zwaan-labs/zwaan-inference/main/assets/branding/zwaan.png" width="144" alt="Zwaan Inference swan mascot">

# Zwaan Inference (`zwaan-inference`)

**Hardware-adaptive native LLM inference engine — zero-`libllama` GGUF execution, Rust CLI/daemon (`zwaan`, `zwaand`), and zero-dependency Python API & HTTP/SSE SDK.**

[![CI](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/zwaan-labs/zwaan-inference/blob/main/LICENSE)
[![C99 ABI](https://img.shields.io/badge/C%20ABI-v1%20(zero%20libllama)-0a1633.svg)](https://github.com/zwaan-labs/zwaan-inference/blob/main/include/zwaan_engine.h)

[GitHub Repository](https://github.com/zwaan-labs/zwaan-inference) · [Building from Source](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/installation/building-from-source.md) · [Hardware Matrix](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/hardware/compatibility.md) · [Release Notes](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/releases/v0.1.0-beta.5.md)

</div>

---

- **Zero `libllama` native engine:** Independent GGUF loader, contiguous (default) and opt-in paged KV cache (heterogeneous per-layer KV, explicit prefix forking, COW, synchronous `Host<->Gpu` migration), hybrid DeltaNet/HC/QSA/PLE recurrent state, opt-in layer-major MoE streaming, BPE/`gemma4` tokenizers, seeded stochastic sampling, and continuous batching directly over isolated `libggml` (`47` `zwaan_*` C99 ABI symbols).
- **Up to `331.8 tok/s` (`+11.5%` decode vs. vanilla `llama.cpp` `1579b02`):** Measured on RTX 3050 Ti 4 GB (`Qwen2.5-0.5B-Instruct`, `Q4_0`, `n=5`, `7/7` exact greedy hash parity).
- **`~268 MiB` lower peak VRAM & `1.30–1.55×` faster warm load:** Dynamic `n_outputs=1` logits workspace on tested `Q4` configs (prefill caveats disclosed below).
- **Zero Python runtime dependencies:** Linux `x86_64` CPU (`manylinux_2_28_x86_64`, `6.36 MiB`) + optional disjoint `zwaan-inference-cuda` plugin (zero bundled NVIDIA binaries).

<p align="center">
  <img src="https://raw.githubusercontent.com/zwaan-labs/zwaan-inference/main/assets/branding/benchmark-overview.svg" alt="Zwaan Native vs Vanilla llama.cpp 1579b02 Decode Throughput and Peak VRAM chart">
</p>

## Platform & Distribution Scope (`v0.1.0-beta.5`)

| Target Platform | `pip install` / Download Behavior | Verification & Scope |
| --- | --- | --- |
| **Linux `x86_64` (CPU — PyPI default wheel)** | `pip install --pre "zwaan-inference==0.1.0b5"` (`manylinux_2_28_x86_64`, `ZERO libllama`, `ZERO libgomp`) | Physically tested (`i5-11300H`); release wheel builds with `-DGGML_OPENMP=OFF` and `GGML_CPU_ALL_VARIANTS=ON`. Includes `libzwaan_native_{core,runtime,engine}.so.1` + `libggml` CPU variants, `zwaan`, `zwaand`, and `ZwaanClient` |
| **Linux `x86_64` (NVIDIA CUDA — disjoint plugin)** | `pip install --pre "zwaan-inference[cuda]==0.1.0b5"` (`zwaan-inference-cuda==0.1.0b5`) | Physically tested locally on **RTX 3050 Ti 4 GB (SM 8.6, CUDA `13.5.79`)**; release plugin builds against **CUDA `12.8`** (`zwaan_cuda/_lib/libggml-cuda.so`, zero file overlap, zero bundled NVIDIA binaries). Prior Colab T4 (SM 7.5) run was `v0.1.0-beta.1` only |
| **Windows `x86_64` (CPU & CUDA 12.8 portable ZIPs)** | Download from [GitHub Releases](https://github.com/zwaan-labs/zwaan-inference/releases/tag/v0.1.0-beta.5) (no Windows PyPI wheels) | CPU verified on hosted CI (`windows-2022`); CUDA 12.8 ZIP is **compile-only CI** in Z6 (`75-virtual;80-virtual;86-real;89-real`). Prior `v0.1.0-beta.2` physical test covered SM 8.6 + `Qwen2.5-0.5B Q4_0` only. Requires external NVIDIA driver, VC++ redist, and CUDA 12.8 runtime DLLs |
| **macOS `arm64` & `x86_64` (Experimental portable `.tar.gz`)** | Download from [GitHub Releases](https://github.com/zwaan-labs/zwaan-inference/releases/tag/v0.1.0-beta.5) (no macOS PyPI wheels) | Unsigned, un-notarized `-cpu.tar.gz` (**hosted CI CPU only**, physical Mac `NOT_TESTED`) and experimental `-metal.tar.gz` (**compile-only / `NOT_TESTED`**) |
| **Linux ARM64, ROCm** | **Unsupported for prebuilt native binaries** (sdist installs pure-Python `ZwaanClient` SDK only) | ROCm/HIP is compile-only (`NOT_TESTED` on hardware); Linux ARM64 native engine requires building from source |

## Quick Usage

### 1. Direct In-Process Native Inference in Python (Linux `x86_64`, Zero `libllama`)

```python
from zwaan import NativeEngine

with NativeEngine() as engine:
    print(engine.capabilities(), engine.devices())
    with engine.load_model("/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf") as model:
        print(model.generate("Explain KV cache paging in one sentence:", max_tokens=64))
```

### 2. Bundled CLI & OpenAI-Compatible Daemon (`zwaan`, `zwaand`)

```bash
zwaan --version
zwaan plan --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
zwaan chat --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --temp 0 --max-tokens 64 "Explain KV cache paging in one sentence."
```

Or start the local OpenAI-compatible daemon and connect via the pure-stdlib HTTP/SSE client:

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

## Supported Native Architectures & Known Limitations

- **Supported native zero-`libllama` runtime (`libzwaan_native_engine`, `159`-entry canonical registry):** `34` **`VERIFIED_REAL_MODEL`** (`cpu_x86_64=35/64/9/51`, `cuda_sm75=33`, `cuda_sm86=7` unchanged; `33` primitives, `44` `ggml_type` enums), `64` **`VERIFIED_SYNTHETIC`**, `10` **`PARTIAL`** (incl. `plamo2` [GPU non-finite + CPU `[0]*16`], `bitnet` CPU-only, `gemma4-moe`, `qwen4exp`, `kimi-linear`, 5 encoders), and `51` **`UNSUPPORTED`** (fail-closed `ZWAAN_STATUS_UNSUPPORTED`). See [`docs/architecture/compatibility-registry.json`](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/architecture/compatibility-registry.json).
- **GGML patch honesty (`D-04`):** Pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (`SHA-256 9b1f8482...`) remains **`INTERIM_RETAINED`** (`REMOVAL_CANDIDATE` across both MoE and dense CPU `Q4_0`/`Q4_K` after native `ZwaanBlockQ4_0x8` & `ZwaanBlockQ4_Kx8` beat `off`/`ggml_repack`/`pr33386` on Colab SM75/AVX-512; do not claim "zero GGML patches" until removed).
- **Opt-in Z5–Z10 levers & numerical caveats:** `ZWAAN_SCHED_OP_OFFLOAD=0`, `ZWAAN_CPU_REPACK=1|native` (`Q2_K` disabled), `ZWAAN_PLE_CONT`, `meta_controller_enabled=false`, and `shadow_scratch_slots=0` stay OFF by default. Upstream GGML issues (`#34`, `#35`, `#36`) remain open.
- **`Q4_0` KV cache is experimental (not default):** native execution defaults to `F16` KV (`Q4_0` KV measured `PPL 774.173`, `KL=3.7120`, `Top-1=1/9` on `qwen2.5-q4_k_m` SM86).
- **Observed-vs-enforced safety caveat (`D-11`):** *"A sampled measurement is not proof that a resource floor was continuously maintained."*
- **Zero automatic telemetry:** Zwaan never phones home. To help test additional hardware, run `zwaan bench --share --hardware-only --markdown`, review the anonymized output locally, and paste it manually into [Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports).

## Verified Native Benchmark Snapshot (`Qwen2.5-0.5B-Instruct`, CUDA)

Measured on **RTX 3050 Ti Laptop GPU (4 GB VRAM, SM 8.6), Intel i5-11300H (4 threads), 32 GiB RAM, Linux x86_64**, `n=5` rotated mirror trials, compared against vanilla `llama.cpp` revision `1579b02` ([raw JSON](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/measurements/v3-integration/v3_integration_perf_gate.json), [G3-P report](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/measurements/g3p-perf-sprint/G3P_FINAL_REPORT.md)):

- **Decode (`Q4_0`, `256p/64d`, warm):** **`331.8 tok/s`** vs. `297.5 tok/s` vanilla (**`+11.5%`** GPU greedy; **`+5.4%`** at `312.4` vs. `296.4 tok/s` with full `608 KiB` logits D2H every token), **`7/7` integrated greedy hash parity** (`19/19` in G3-P C1).
- **Prefill (transparent trade-off):** 1st-call warm prefill currently trails vanilla `1579b02` by `3.7%–11.9%` (`7,013.7` vs. `7,965.3 tok/s` `Q4_0` `256p`; `13,868–14,146 tok/s` steady-state), and cold-disk prefill trails (`1,860.3` vs. `3,307.5 tok/s`) due to lazy CPU `token_embd` mmap faulting while cold `load + TTFT` is `-4.0%` faster (`1,508.2` vs. `1,571.1 ms`).
- **Peak VRAM (`Q4_0` / `Q4_K_M`, `n_ctx=2048`, `n_ubatch=512`):** `408 / 450 MiB` vs. `676 / 718 MiB` vanilla (**`~268 MiB` lower**), caused by reserving `n_outputs=1` instead of `n_ubatch=512` compute logits (`271.76 MiB` workspace delta on 151,936-vocab Qwen2.5; scales with `(n_ubatch - 1) * n_vocab * 4 B` and does not generalize as a fixed saving to smaller-vocab models).

*Scope disclosure:* These CUDA numbers apply solely to `Qwen2.5-0.5B-Instruct` on RTX 3050 Ti 4 GB vs. `llama.cpp` `1579b02` and are not a general speed claim over `llama.cpp`.

## License & Third-Party Attribution

Zwaan Inference is licensed under the [Apache License 2.0](https://github.com/zwaan-labs/zwaan-inference/blob/main/LICENSE). Prebuilt Linux `x86_64` wheels bundle GGML under the MIT License; see [THIRD_PARTY_LICENSES.txt](https://github.com/zwaan-labs/zwaan-inference/blob/main/THIRD_PARTY_LICENSES.txt).
