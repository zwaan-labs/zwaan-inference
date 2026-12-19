# Hardware Compatibility

Zwaan selects execution policies via **runtime hardware capabilities** rather than hardcoded GPU model names or fixed device indices.

## Verified & Planned Backends

| Backend / Hardware | Discovery | Native Engine | Reference Engine | Verification Status |
| --- | --- | --- | --- | --- |
| **NVIDIA CUDA (RTX 3050 Ti 4 GB, SM 8.6)** | NVML (D3cold-safe) + CUDA runtime | Verified (`Qwen2` dense, Z0.2/Z1.0/Z1.1 + opt-in audited Z2 paged KV `v0.1.0-alpha.4`; Z3 `sprint/z3-continuous-batching` verified: `z3_native_live`, `z3_http_live`, `z3_bench` `c=16` `2.22×`, `compute-sanitizer` `4/4` paged + `memcheck` Graphs-OFF `0 errors`) | Verified (Dense, MoE, Hybrid, P3, S1/K1) | **`VERIFIED`** |
| **NVIDIA CUDA (Tesla T4 SM 7.5)** | NVML + CUDA runtime | Verified (`v0.1.0-alpha.4` Z2; Z3 `sprint/z3-continuous-batching` verified using `0.1.0a4` GGML `1579b02` substrate: `c99_abi`, `paged_kv 485/485`, `sampling 257/257`, `native_z1 332/332`, `z2_integration 1043/1043`, `memcheck 0 errors`, `z3_http_live 2/2`, `z3_bench` `c=8` `527.2 tok/s`; caveat: `z3_native_live_gpu` matched-shape `temp=0.8` slot 0 vs 2 diverged at step 4 — flagged `UNEXPLAINED` for audit, and 2-vCPU `z2_boundary` CPU half timed out @ 600s) | Verified (Colab / cloud runs) | **`VERIFIED` (with documented T4 caveat)** |
| **NVIDIA CUDA (L4 SM 8.9, A100 SM 8.0)** | NVML + CUDA runtime | Multi-arch compiled (`alpha.3`/`alpha.4`/Z3 native matrix **`NOT_TESTED`**) | Verified (Colab / cloud runs) | **`VERIFIED` (Reference) / `NOT_TESTED` (native)** |
| **CPU x86_64 Linux (AVX2)** | Sysfs topology + `/proc/meminfo` + PSI + cgroup v2 (`Z5` research: `19.9 GB/s` single-thread vs `38.1–38.7 GB/s` multi-thread DDR probe on `i5-11300H`) | Verified (`v0.1.0-alpha.4` Z2; Z3 `sprint/z3-continuous-batching`: `ASan+UBSan+LSan` `302/302` paged + loader clean, `TSan 454/454`, `z3_native_live` CPU, `z3_bench` CPU) | Verified | **`VERIFIED`** |
| **Intel Integrated GPU (Vulkan UMA)** | Sysfs + Vulkan ICD check + PCI dedup | Experimental | Experimental (P3/S1 RAM->RAM copies disabled) | **`VERIFIED` discovery / Experimental compute** |
| **AMD ROCm / HIP** | `amdgpu` sysfs/hwmon | Compile-only (`ARGUS_HIP`) | Compile-only (`scripts/rocm_headless_bench.sh`) | **`COMPILE_VERIFIED` / Hardware `NOT TESTED`** |
| **NVIDIA Blackwell (SM 10.0 / 12.0)** | — | — | — | **`NOT TESTED`** |
| **Apple Silicon (Metal / macOS)** | Backend enum reserved | — | — | **`NOT TESTED`** |

## Physical Device Deduplication

When a single physical GPU is exposed simultaneously through CUDA and Vulkan, Zwaan normalizes its canonical lowercase PCI bus ID (`dddd:bb:dd.f`) and deduplicates VRAM accounting so the same memory pool is never budgeted twice.

## Reporting Your Hardware (Manual, Privacy-Friendly, Zero Telemetry)

Zwaan Inference includes **zero automatic telemetry** and never sends data over the network. Help expand verified hardware coverage by generating a local anonymized report, reviewing it yourself, and pasting it into [Discussions — Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) (or opening a **Hardware Compatibility Issue** for concrete bugs):

```bash
# Hardware topology + DDR bandwidth only (local-only, strips paths, usernames, PCI IDs, tokens)
zwaan bench --share --hardware-only --markdown
```

To include an anonymized model benchmark alongside your hardware profile, pass `--model /path/to/model.gguf` (review the printed Markdown before posting manually).
