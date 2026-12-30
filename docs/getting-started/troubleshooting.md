# Troubleshooting

## Native Engine Cannot Locate `libzwaan_native_engine.so`

`--engine-backend native` strictly refuses to fall back to `libzwaan_engine.so` or `llama-server`.
Set the explicit library path or add its directory to `LD_LIBRARY_PATH`:

```bash
export ZWAAN_NATIVE_ENGINE_LIB=/path/to/libzwaan_native_engine.so
export LD_LIBRARY_PATH=/path/to/dir-with-libggml:$LD_LIBRARY_PATH
```

## `ZWAAN_STATUS_UNSUPPORTED` on Native Backend

Native runtime currently tracks `159` canonical architectures in [`docs/architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) (`45` `VERIFIED_REAL_MODEL`, `112` `VERIFIED_SYNTHETIC`, `2` `PARTIAL` [`gemma4-moe`, `plamo2`], `0` `UNSUPPORTED` overall; `56` recorded real-model checkpoints across `45` CPU, `43` SM 7.5, and `7` SM 8.6 architectures — see [Hardware & Model Compatibility](../hardware/README.md)) with continuous batching and opt-in paged KV (`--engine inprocess --engine-backend native` is the default). Unsupported architectures/dtypes return `ZWAAN_STATUS_UNSUPPORTED` without silent fallback; use `--engine-backend reference` only when explicitly testing the optional legacy transition adapter.

## Admission Rejected Before Model Load

Zwaan checks free VRAM, host `MemAvailable`, swap, cgroup limits, and Linux PSI before allocating large buffers.
Inspect the rejection reason with:

```bash
zwaan plan --model /path/to/model.gguf
```

Common fixes:
- Lower context length (`--num-ctx 8192` or `--num-ctx auto`).
- Use `q8_0` KV (`--kv-cache-type q8_0`) where policy-gated (`hd <= 256`, FlashAttention ON). Keep `q4_0` KV strictly `EXPERIMENTAL` / opt-in only (`PPL 774.173`, `KL=3.7120`, `Top-1=1/9` on `qwen2.5-q4_k_m` SM86).
- Close GPU desktop consumers before large loads.

## Legacy ARGUS Config Not Picked Up?

`zwaan` automatically reuses `~/.argus_runtime` when `~/.config/zwaan` does not yet exist and never deletes or moves legacy files. If both exist, `~/.config/zwaan` takes precedence unless `ZWAAN_RUNTIME_DIR` is explicitly set.

## Unsupported Platform / Source-Only `pip install`

Prebuilt native wheels target **Linux `x86_64`**. On macOS, Windows, or Linux ARM64, `pip install --pre "zwaan-inference==0.1.1a1"` falls back to the source distribution (installing the pure-Python `ZwaanClient` HTTP/SSE SDK only); calling `NativeEngine()` or `zwaan` will report that prebuilt native binaries are unavailable on your host. Build from source on supported toolchains or point `ZwaanClient` at a remote `zwaand` instance.

## CUDA Not Detected in a CUDA Wheel

Zwaan wheels never redistribute proprietary NVIDIA CUDA runtime libraries (`libcudart`, `libcublas`, `libcublasLt`). On Linux `x86_64`, `pip install --pre "zwaan-inference[cuda]==0.1.1a1"` installs `zwaan-inference-cuda==0.1.1a1` together with `nvidia-cuda-runtime-cu12` and `nvidia-cublas-cu12` automatically (you still need a CUDA 12–compatible NVIDIA host driver). If you installed with `--no-deps`, make sure either the system CUDA toolkit (`/usr/local/cuda/lib64` or `/opt/cuda/lib64`) or `pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12` is available. When no CUDA runtime or GPU is present, Zwaan falls back cleanly to CPU without crashing.

## Diagnostics Snapshot & Privacy-Friendly Hardware Report

```bash
zwaan doctor --json
zwaan bench --share --hardware-only --markdown   # Local-only anonymized report (never uploads)
```
