# Hardware Compatibility

Zwaan selects execution policies via **runtime hardware capabilities** rather than hardcoded GPU model names or fixed device indices.

## Verified & Planned Backends

| Backend / Hardware | Discovery | Native Engine | Reference Engine | Verification Status |
| --- | --- | --- | --- | --- |
| **NVIDIA CUDA (RTX 3050 Ti 4 GB, SM 8.6)** | NVML (D3cold-safe) + CUDA runtime | Verified (`Qwen2` dense, Z0.2/Z1.0/Z1.1 + opt-in audited Z2 paged KV `v0.1.0-alpha.4`; Z3 `sprint/z3-continuous-batching` + independent adversarial audit `2026-12-20` verified: 5 P1 scheduler fixes + `z3_audit_regressions 4/4`, `z3_native_live` GPU/CPU, `z3_http_live` `paged=0/1`, `z3_bench` spot-check `c=8` `491–492 tok/s` vs `static 451`/`serial 242`, `test_zwaan_z2_boundary --gpu-only` `51` rows `3/3` neg-controls, teacher-forced batch-order matrix `0` Z3-vs-`alpha.4` mismatches (`GON`/`GOFF`), `compute-sanitizer` `4/4` paged `485/485`, `memcheck` `z3_native_live` Graphs ON `0 errors` (`197.86s`), `synccheck` `z3_native_live` Graphs ON `0 errors` (`44.48s`), bounded `racecheck` probe (`paged=0/1`, fork+mixed) Graphs ON/OFF `0 hazards (0 errors, 0 warnings)`; caveat: `initcheck` reports `38,800` upstream `ggml-cuda` MMQ `src1_q8_1_padding` reads — see [`../research/ggml-mmq-initcheck/`](../research/ggml-mmq-initcheck/), and full `z3_native_live` `racecheck` timed out at `240s`) | Verified (Dense, MoE, Hybrid, P3, S1/K1) | **`VERIFIED` (not `initcheck`-clean)** |
| **NVIDIA CUDA (Tesla T4 SM 7.5)** | NVML + CUDA runtime | Verified (`v0.1.0-alpha.4` Z2; Z3 `sprint/z3-continuous-batching` freshly built over verified `0.1.0a4` `ggml-1579b02` substrate — full 2-vCPU `ggml-cuda` rebuild exceeded practical time at `17%`/18m: `22/22` Phase B5 checks PASS + independent adversarial audit `2026-12-20`: full T4 SM75 teacher-forced batch-order matrix `z3_sm75_{gon,goff}` vs `alpha4_sm75_{gon,goff}` `0` Z3-vs-`alpha.4` mismatches (`routing_failures=0`, `paged` perm/ph `0.0`, `solo_s0_vs_s2` fixed `0.0` vs `alpha.4 19.20–19.41`), `c99_abi` PASS (`cuda devices=2`), bounded SM75 `compute-sanitizer` (`paged=0/1`, fork+mixed, Graphs ON): `synccheck` `0 errors`, `memcheck --leak-check full` `0 errors` / `0 bytes leaked`, `racecheck` `0 hazards (0 errors, 0 warnings)`; SM75 `contig+FA` `div=9` `tf=0.3628`/`free=15.6963` matches `alpha.4` identically and root-causes as `INHERITED_KERNEL_NUMERICS` in `fattn-mma-f16` `VKQ_C` FP16 accum — see [`../research/ggml-fattn-fp16acc/`](../research/ggml-fattn-fp16acc/)) | Verified (Colab / cloud runs) | **`VERIFIED` (substrate reused; not `initcheck`-clean)** |
| **NVIDIA CUDA (L4 SM 8.9, A100 SM 8.0)** | NVML + CUDA runtime | Multi-arch compiled (`alpha.3`/`alpha.4`/Z3 native matrix **`NOT_TESTED`**) | Verified (Colab / cloud runs) | **`VERIFIED` (Reference) / `NOT_TESTED` (native)** |
| **CPU x86_64 Linux (AVX2)** | Sysfs topology + `/proc/meminfo` + PSI + cgroup v2 (`Z5` research: `19.9 GB/s` single-thread vs `38.1–38.7 GB/s` multi-thread DDR probe on `i5-11300H`) | Verified (`v0.1.0-alpha.4` Z2; Z3 `sprint/z3-continuous-batching`: `ASan+UBSan+LSan` `302/302` paged + loader clean, `TSan 454/454`, `z3_native_live` CPU, `z3_bench` CPU) | Verified | **`VERIFIED`** |
| **Windows x86_64 CPU (MSVC 14.44, AVX2)** | `GlobalMemoryStatusEx` + Win32 platform layer (PSI/cgroup unavailable, swap=0 semantics documented) | Verified portable ZIP (`v0.1.0-beta.2`, `Qwen2.5-0.5B Q4_0`, 47 ABI symbols, zero `libllama`). Teacher-forced vs Linux CPU: `15/16` (`fa=true`, peak diff `0.675467`, step-12 margin `0.022440`), `16/16` (`fa=false`) | N/A (native-only ZIP) | **`VERIFIED` (Qwen2 only; non-Qwen2 `NOT_TESTED`)** |
| **Windows x86_64 CUDA 12.8 (RTX 3050 Ti 4 GB, SM 8.6)** | `nvidia-smi` fallback + WDDM reconciled VRAM (`total - free`) | Verified portable ZIP (`v0.1.0-beta.2`, `Qwen2.5-0.5B Q4_0`, `16/16` teacher-forced vs Linux CPU, CUDA 12.8/13.5 coexistence, Unicode+space paths, `validate-windows-gpu.ps1 -Profile full`). Embedded `SM 7.5`/`8.0`/`8.9` via `cuobjdump` (`153` modules each) | N/A (native-only ZIP) | **`VERIFIED` (SM 8.6 + Qwen2 only; SM 7.5/8.0/8.9 & non-Qwen2 `NOT_TESTED`)** |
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
