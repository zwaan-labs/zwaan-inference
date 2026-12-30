# Quickstart

## Option A: Install Prebuilt Native Wheel (Linux `x86_64` CPU, Zero `libllama`)

On Linux `x86_64`, the `zwaan-inference` native wheel bundles the Python API (`NativeEngine`, `ZwaanClient`), `zwaan` CLI, `zwaand` daemon, and `libzwaan_native_{core,runtime,engine}.so.1` + `libggml` CPU libraries with zero `libllama` dependency:

```bash
pip install --pre "zwaan-inference==0.1.1a1"
# Or with disjoint CUDA 12 backend plugin on Linux x86_64:
# pip install --pre "zwaan-inference[cuda]==0.1.1a1"
zwaan --version
zwaan plan --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

Run native inference directly in Python (no daemon, no `LD_LIBRARY_PATH`):

```python
from zwaan import NativeEngine

with NativeEngine() as engine:
    with engine.load_model("/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf") as model:
        print(model.generate("Explain KV cache paging in one sentence:", max_tokens=64))
```

*(Note: `pip install --pre "zwaan-inference==0.1.1a1"` and `pip install --pre "zwaan-inference[cuda]==0.1.1a1"` install the Linux `x86_64` CPU wheel and disjoint CUDA 12.8 plugin from PyPI. On Windows `x86_64`, download the separate CPU or CUDA 12.8 portable ZIP archives from [GitHub Releases](https://github.com/zwaan-labs/zwaan-inference/releases/tag/v0.1.1-alpha.1) — see [Windows Installation](../installation/windows.md); there are no Windows PyPI wheels. Experimental macOS `arm64`/`x86_64` portable `.tar.gz` archives (unsigned/un-notarized, hosted CI CPU only, Metal compile-only/`NOT_TESTED`) are published on [GitHub Releases](https://github.com/zwaan-labs/zwaan-inference/releases/tag/v0.1.1-alpha.1) — see [macOS Installation](../installation/macos.md); macOS PyPI wheels are not yet published. Linux ARM64, ROCm, and other unsupported platforms receive the pure-Python `ZwaanClient` sdist only.)*

## Option A2: Windows `x86_64` Portable ZIPs (GitHub Releases, Zero `libllama`)

Download either archive from [GitHub Releases](https://github.com/zwaan-labs/zwaan-inference/releases/tag/v0.1.1-alpha.1) and verify its `.sha256` checksum:

- `zwaan-inference-0.1.1-alpha.1-windows-x86_64-cpu.zip` (requires Microsoft Visual C++ Redistributable x64)
- `zwaan-inference-0.1.1-alpha.1-windows-x86_64-cuda.zip` (requires NVIDIA driver compatible with CUDA 12.8, VC++ Redistributable x64, and CUDA 12.8 runtime DLLs `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`; CUDA 13.5 coexistence is supported when CUDA 12.8 is also installed)

```powershell
.\start-zwaan.ps1 --version
.\start-zwaan.ps1 doctor --json
.\zwaan.exe chat --engine inprocess --engine-backend native --model C:\models\qwen2.5-0.5b-instruct-q4_0.gguf --temp 0 --max-tokens 64 "Explain KV cache paging in one sentence."
```

## Option B: Build from Source

### Prerequisites

- Linux `x86_64` (tested primary environment)
- Rust `stable` (`cargo`, `rustc`) for `zwaan` CLI and `zwaand` daemon
- CMake `>= 3.18` and C++17 compiler (`g++` or `clang++`) for native shared libraries
- Optional: CUDA toolkit for GPU execution, Python `>= 3.10` for the stdlib API/SDK

### 1. Build and Install `zwaan` & `zwaand`

```bash
cargo build --manifest-path rust/Cargo.toml --release --bins
./scripts/install_zwaan.sh
```

Verify installation:

```bash
zwaan version
zwaan doctor --json
```

## 2. Preview Placement for Any GGUF Model

Before loading a model, inspect how Zwaan plans VRAM, host RAM, KV cache, and MoE offload on your machine:

```bash
zwaan plan --model /path/to/model.gguf
```

## 3. Native In-Process Execution (Zero `libllama`)

Canonical compatibility registry (`159` entries, `33` primitives, `44` `ggml_type` enums): **`34` `VERIFIED_REAL_MODEL`** (`cpu_x86_64=35/64/9/51`, `cuda_sm75=33`, `cuda_sm86=7` unchanged), **`64` `VERIFIED_SYNTHETIC`**, **`10` `PARTIAL`** (incl. `plamo2` [GPU non-finite + CPU `[0]*16`], `bitnet` CPU-only, `qwen4exp` [`pp>2048` `HARDWARE_BLOCKED`, needs `>=48 GB` RAM], `gemma4-moe`), **`51` `UNSUPPORTED`** fail-closed: see [`docs/architecture/compatibility-registry.json`](../architecture/compatibility-registry.json) and [`z10f-unsupported-partial-grouping.md`](../architecture/z10f-unsupported-partial-grouping.md). On Windows `x86_64`, physical validation currently covers **Qwen2.5-0.5B-Instruct `Q4_0`** on CPU and RTX 3050 Ti SM 8.6 only (`SM 7.5`/`8.0`/`8.9` and non-Qwen2 Windows runs remain `NOT_TESTED`).

1. Build `libzwaan_native_{core,runtime,engine}.so` (see [Building from Source](../installation/building-from-source.md)).
2. Point `ZWAAN_NATIVE_ENGINE_LIB` at `libzwaan_native_engine.so` (or place it beside `zwaan`).
3. Run:

```bash
zwaan chat --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --temp 0 --max-tokens 64 "Explain KV cache paging in one sentence."
```

## 4. Start the OpenAI-Compatible Daemon

```bash
zwaan start --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --num-ctx 2048 --port 8090 --wait
```

Query the running daemon:

```bash
curl -s http://127.0.0.1:8090/health
```

Or use the zero-dependency Python client:

```python
from zwaan import ZwaanClient

client = ZwaanClient("http://127.0.0.1:8090")
print(client.status())
```

## Systemd User Service (Optional)

```bash
install -Dm644 scripts/systemd/zwaand.service ~/.config/systemd/user/zwaand.service
systemctl --user daemon-reload
systemctl --user enable --now zwaand.service
```
