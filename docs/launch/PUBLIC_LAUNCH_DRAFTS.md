# Zwaan Inference `v0.1.0-alpha.2` — Public Launch Drafts

> **ARCHIVED HISTORICAL DRAFT — SUPERSEDED.** Retained solely for provenance of the `v0.1.0-alpha.2` launch era (`35` symbols, Qwen2-only). For current drafts, see [`docs/visibility-drafts/community-announcements.md`](../visibility-drafts/community-announcements.md) and [`docs/releases/v0.1.0-draft.md`](../releases/v0.1.0-draft.md).
> **Status:** Historical draft copy only. **Do NOT post.**
> **Evidence rules:** Every performance claim below traces directly to [`docs/measurements/v3-integration/v3_integration_perf_gate.json`](../measurements/v3-integration/v3_integration_perf_gate.json) and [`docs/measurements/g3p-perf-sprint/G3P_FINAL_REPORT.md`](../measurements/g3p-perf-sprint/G3P_FINAL_REPORT.md). No general speed claims over `llama.cpp`, no unverified hardware claims, and explicit scope disclosure throughout.

---

## 1. Hacker News (`Show HN`)

**Title:**
`Show HN: Zwaan Inference v0.1.0-alpha.2 – Independent GGUF inference runtime without libllama`

**Text:**
```text
Hi HN,

I've been working on Zwaan Inference (formerly ARGUS), an Apache-2.0 LLM inference engine written in Rust and C++/CUDA. v0.1.0-alpha.2 is our first public alpha under Zwaan's independent version line—an independent native runtime that loads GGUF files and executes inference directly over an isolated libggml compute substrate with zero libllama dependency at build or runtime.

Why build this instead of another llama.cpp wrapper?
Earlier versions started as low-VRAM memory patches on top of llama.cpp (layer-major MoE prefill and tiered KV placement for 4 GB laptop GPUs). As we added dynamic VRAM/RAM/PSI admission, mid-prefill cancellation with deterministic rollback, and per-context ownership, maintaining intrusive patches against upstream internals became brittle. In Zwaan Inference we separated concerns cleanly:

- A Rust control plane (zwaan / zwaand) handling GGUF inspection, physical PCI GPU deduplication, cgroup/PSI/MemAvailable admission, and an OpenAI-compatible HTTP/SSE daemon.
- A backend-independent C99 ABI (include/zwaan_engine.h, 35 symbols, zero llama_* or ggml_* types).
- A native C++ runtime (libzwaan_native_{core,runtime,engine}.so) that owns the GGUF loader (22 malformed-file security tests), ArgusBufferPool, contiguous KV cache, byte-level BPE tokenizer, and execution graph directly on top of libggml.

What works today (and what does NOT yet):
- Native zero-libllama execution currently supports Qwen2 dense (F16, Q4_0, Q4_K_M) with greedy sampling only. Unsupported architectures explicitly return ZWAAN_STATUS_UNSUPPORTED rather than silently falling back.
- MoE and hybrid models (Gemma 4, Qwen4) still use our optional source-built patched llama.cpp reference adapter; native MoE execution is next (G4).
- Prebuilt Linux x86_64 CPU wheels ship via `pip install zwaan-inference==0.1.0a2` (manylinux_2_28, zero libllama, includes Python ctypes API + bundled zwaan/zwaand binaries). CUDA acceleration is packaged as a disjoint `zwaan-inference-cuda` plugin linking system CUDA or official NVIDIA PyPI runtime wheels (no proprietary NVIDIA libraries redistributed). macOS, Windows, ARM64, and ROCm are not yet prebuilt/hardware-tested.

Measured numbers on one concrete setup (RTX 3050 Ti 4 GB SM 8.6, i5-11300H, 32 GiB RAM, Qwen2.5-0.5B-Instruct, n=5 rotated trials vs. vanilla llama.cpp rev 1579b02):
- Q4_0 256p/64d warm decode: 331.8 tok/s vs. 297.5 tok/s (+11.5% with GPU-side greedy argmax; +5.4% at 312.4 vs. 296.4 tok/s even when copying full 608 KiB logits D2H every token).
- Q4_K_M 256p/64d warm decode: 291.9 tok/s vs. 266.4 tok/s (+9.5%).
- Where we trail vanilla: 1st-call warm prefill is 3.7%–11.9% slower due to ~4–14 ms init overhead (steady-state warm prefill matches/exceeds vanilla), and cold-disk prefill is slower (1,860 vs. 3,308 tok/s) because token_embd stays lazily mmap-ed on CPU, though combined cold load+TTFT is 4.0% faster.
- Peak VRAM on Qwen2.5-0.5B Q4 (n_ctx=2048, n_ubatch=512): 408/450 MiB vs. 676/718 MiB (~268 MiB lower). Allocation breakdown shows this comes from reserving n_outputs=1 instead of n_ubatch=512 logits (271.76 MiB delta on Qwen's 151,936 vocab)—it scales with (n_ubatch - 1) * n_vocab * 4 B and should not be extrapolated as a fixed saving to smaller-vocab models.
- Correctness: 801/801 intermediate tensors and 72/72 KV tensors bit-exact (0.00e+00), 22/22 tokenizer parity, 7/7 integrated + 19/19 G3-P greedy output hash parity. Q4_0 KV cache remains experimental on 0.5B due to quantization drift even with Walsh-Hadamard rotation.

This is definitely an early alpha tested mainly on a single 4 GB RTX 3050 Ti + Linux x86_64 CPU. I'd love feedback from people willing to test on other CPUs/GPUs or critique the C ABI and memory admission design.

Repo: https://github.com/zwaan-labs/zwaan-inference
Raw benchmarks & methodology: https://github.com/zwaan-labs/zwaan-inference/tree/main/docs/measurements/v3-integration
```

---

## 2. Reddit (`r/LocalLLaMA`)

**Title:**
`[Alpha] Zwaan Inference v0.1.0-alpha.2: independent zero-libllama GGUF runtime (Qwen2 dense slice, Rust CLI/daemon, Linux x86_64 native wheel)`

**Body:**
```markdown
We just cut `v0.1.0-alpha.2` of **Zwaan Inference** (previously developed as ARGUS) under `zwaan-labs`.

This alpha is our first vertical slice running end-to-end GGUF inference **without `libllama.so`**—using our own GGUF loader, buffer pool, KV cache, BPE tokenizer, and graph runner directly over an isolated `libggml` compute substrate, paired with a Rust control plane (`zwaan` / `zwaand`) and a zero-dependency Python package (`pip install zwaan-inference`).

### Honest scope (please read before testing)
- **Native zero-`libllama` runtime currently supports ONLY Qwen2 dense (`F16`, `Q4_0`, `Q4_K_M`) with greedy decoding.** Trying Gemma 4, Qwen4, Llama, or stochastic sampling returns `ZWAAN_STATUS_UNSUPPORTED` cleanly—no silent fallback.
- **MoE & hybrid models (Gemma 4 26B, Qwen4-35B-A3B with P3 layer-major prefill)** are still on our optional source-built patched `llama.cpp` reference backend; native MoE execution is planned for G4.
- **Tested hardware so far:** Linux `x86_64` CPU (AVX2) and NVIDIA RTX 3050 Ti Laptop 4 GB (SM 8.6). macOS/Metal, Windows, ARM64, AMD ROCm, Blackwell, and multi-GPU are **not tested** yet.
- **`Q4_0` KV cache is experimental** (not default; native defaults to `F16` KV, `Q8_0` KV uses Walsh-Hadamard rotation).

### Verified numbers on RTX 3050 Ti 4 GB (`Qwen2.5-0.5B-Instruct`, `n=5`, vs. vanilla `llama.cpp` `1579b02`)
All raw JSONs and scripts are in [`docs/measurements/v3-integration/`](https://github.com/zwaan-labs/zwaan-inference/tree/main/docs/measurements/v3-integration):

| Workload (`n=5` median) | Vanilla `1579b02` Dec / Pf | Zwaan Native (`0 libllama`) Dec / Pf | Decode Delta | Peak VRAM (Van → Zwaan) |
|---|---:|---:|---:|---:|
| `F16` + `F16` KV, `256p/64d` (warm) | `138.1` / `3,287.9` | **`144.2`** / `3,123.5` | `+4.3%` (`+2.2%` full logits) | `1,304` → `1,034 MiB` |
| `Q4_0` + `F16` KV, `256p/64d` (warm) | `297.5` / `7,965.3` | **`331.8`** / `7,013.7` | **`+11.5%`** (`+5.4%` full logits) | `676` → `408 MiB` |
| `Q4_K_M` + `F16` KV, `256p/64d` (warm) | `266.4` / `4,892.8` | **`291.9`** / `4,448.9` | **`+9.5%`** (`+4.3%` full logits) | `718` → `450 MiB` |
| `Q4_K_M` + `Q8_0` KV (rot), `256p/64d` | `256.7` / `4,608.1` | **`280.6`** / `4,258.1` | `+9.3%` | `712` → `444 MiB` |
| `Q4_K_M` + `F16` KV, `4096p/64d` | `242.6` / `10,910.0` | **`264.4`** / `10,507.1` | `+9.0%` | `752` → `482 MiB` |
| `Q4_K_M` + `F16` KV, `256p/64d` (cold) | `254.0` / `3,307.5` | **`263.6`** / `1,860.3` | `+3.8%` | `718` → `450 MiB` |

Important caveats:
- **Not a general claim over `llama.cpp`:** single-shot 1st-call prefill currently trails vanilla by `3.7%–11.9%` on warm runs (`~4–14 ms` init) and cold prefill trails due to lazy CPU `token_embd` mmap (though combined cold `load + TTFT` is `-4.0%` faster).
- **Why peak VRAM is ~268 MiB lower here:** weights (`330/374 MiB`) and KV (`24 MiB`) are identical. Vanilla `sched_reserve` reserves `n_outputs = n_ubatch = 512` compute logits (`305.77 MiB` on Qwen's 151,936 vocab), while Zwaan reserves `n_outputs = 1` (`34.01 MiB`) and expands only if multi-output `logits_mask` is passed. That delta scales with `(n_ubatch - 1) * n_vocab * 4 B`—expect less on 32K-vocab models.
- **Parity:** `7/7` integrated (`19/19` G3-P) exact greedy output hashes, `801/801` bit-exact intermediate tensors, `72/72` KV tensors, `22/22` tokenizer parity.

### Try it & help test other hardware (zero telemetry)
```bash
pip install zwaan-inference==0.1.0a2   # Linux x86_64 native CPU wheel (zero libllama)
zwaan --version
zwaan bench --share --hardware-only --markdown   # Local-only anonymized report (never auto-uploads)
```
If you run it on another Linux CPU or test the CUDA plugin (`zwaan-inference-cuda`) on a 6–24 GB NVIDIA GPU, we'd really appreciate manual hardware reports in [GitHub Discussions — Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports).

Repo: https://github.com/zwaan-labs/zwaan-inference
```

---

## 3. Hugging Face Community

**Title:**
`Zwaan Inference v0.1.0-alpha.2: Apache-2.0 zero-libllama GGUF runtime (verified on Qwen2.5-0.5B-Instruct)`

**Body:**
```markdown
Sharing an early alpha of **Zwaan Inference (`v0.1.0-alpha.2`)**, an open-source (Apache-2.0) GGUF inference engine built with Rust, C++, and CUDA under [Zwaan Labs](https://github.com/zwaan-labs/zwaan-inference).

This release delivers our first independent vertical slice running GGUF models directly over `libggml` with **zero `libllama` linkage**:
- Independent GGUF loader (`22/22` malformed-file & multi-shard security tests)
- Context-owned `ArgusBufferPool`, contiguous KV cache, and byte-level BPE tokenizer (`22/22` multilingual/code/special-token parity)
- Backend-independent C99 ABI (`include/zwaan_engine.h`, 35 symbols)
- Linux `x86_64` native CPU wheel via `pip install zwaan-inference==0.1.0a2` (bundles Python `NativeEngine` API + `zwaan` CLI + `zwaand` daemon; disjoint `zwaan-inference-cuda` plugin dynamically links system CUDA or official NVIDIA PyPI runtime wheels)

**Current verified scope:**
- Native runtime supports **Qwen2 dense (`F16`, `Q4_0`, `Q4_K_M`)** with greedy decoding (`801/801` bit-exact intermediate tensors and `72/72` KV tensors on `Qwen2.5-0.5B-Instruct`).
- On RTX 3050 Ti 4 GB (`n=5`, vs. vanilla `llama.cpp` `1579b02`): `331.8 tok/s` (`+11.5%`) `Q4_0` warm decode, `291.9 tok/s` (`+9.5%`) `Q4_K_M` warm decode, `~268 MiB` lower peak VRAM in tested `n_ubatch=512` runs (due to `n_outputs=1` vs. `512` compute logits reservation), and `7/7` exact greedy hash parity. Single-shot 1st-call warm prefill currently trails vanilla by `3.7%–11.9%`.
- `Q4_0` KV cache remains experimental on 0.5B; MoE/hybrid architectures (Gemma 4, Qwen4) are planned for G4.

We are looking for community testing across diverse Linux CPUs and GPUs (especially larger Qwen2 dense GGUFs and non-3050 Ti NVIDIA cards). All benchmark data and reproduction commands are in the repo:
https://github.com/zwaan-labs/zwaan-inference
```

---

## 4. GitHub Discussions (`Announcements` / `Hardware Reports`)

**Title:**
`Zwaan Inference v0.1.0-alpha.2 — Independent Native Runtime Alpha & Call for Hardware Reports`

**Body:**
```markdown
`v0.1.0-alpha.2` is our first public alpha under Zwaan Inference's independent product version line, combining the **Zwaan Labs** open-source foundation with our first **zero-`libllama` native GGUF engine** (G0–G3 + G3-P).

### What is included in `v0.1.0-alpha.2`
- **Native zero-`libllama` engine (`libzwaan_native_{core,runtime,engine}.so`):** Qwen2 dense (`F16`, `Q4_0`, `Q4_K_M`) verified bit-exact (`801/801` intermediate tensors, `72/72` KV tensors, `22/22` tokenizer parity, `60/60` safety/cancellation tests, `85/85` weight materialization tests).
- **Linux `x86_64` native wheel (`zwaan-inference==0.1.0a2`):** `pip install` delivers `NativeEngine` Python API, `ZwaanClient` HTTP/SSE SDK, `zwaan` CLI, and `zwaand` daemon out of the box on Linux `x86_64` CPU (`manylinux_2_28`). Disjoint CUDA plugin (`zwaan-inference-cuda`) builds/links without redistributing proprietary NVIDIA libraries.
- **Verified baseline (RTX 3050 Ti 4 GB, `Qwen2.5-0.5B-Instruct`, `n=5`, vs. vanilla `llama.cpp` `1579b02`):** `331.8 tok/s` `Q4_0` warm decode (`+11.5%`), `291.9 tok/s` `Q4_K_M` (`+9.5%`), `7/7` hash parity, `~268 MiB` lower peak VRAM (`n_outputs=1` vs. `512` compute logits reservation). 1st-call prefill currently trails vanilla by `3.7%–11.9%`.

### Known limitations (feature-frozen for alpha)
- Native engine supports **Qwen2 dense + greedy sampling only** (Gemma 4, Qwen4 MoE, stochastic sampling, and other families are tracked for G4).
- `Q4_0` KV cache is experimental (not default).
- macOS, Windows, ARM64, AMD ROCm, NVIDIA Blackwell, and multi-GPU are untested on physical hardware.

### How you can help (zero automatic telemetry)
We never collect automatic telemetry. If you test on another CPU or GPU, you can generate a local anonymized hardware summary and paste it into **[Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports)**:

```bash
zwaan bench --share --hardware-only --markdown
```

For full reproduction instructions and known limitations, see [`docs/releases/v0.1.0-alpha.2.md`](https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/releases/v0.1.0-alpha.2.md).
```
