# Quickstart

## Option A: Install Prebuilt Native Wheel (Linux `x86_64` CPU, Zero `libllama`)

On Linux `x86_64`, the `zwaan-inference` native wheel bundles the Python API (`NativeEngine`, `ZwaanClient`), `zwaan` CLI, `zwaand` daemon, and `libzwaan_native_{core,runtime,engine}.so.1` + `libggml` CPU libraries with zero `libllama` dependency:

```bash
pip install --pre "zwaan-inference==0.1.0a5"
# Or with disjoint CUDA 12 backend plugin on Linux x86_64:
# pip install --pre "zwaan-inference[cuda]==0.1.0a5"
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

*(Note: `pip install --pre "zwaan-inference==0.1.0a5"` and `pip install --pre "zwaan-inference[cuda]==0.1.0a5"` install the Linux `x86_64` CPU wheel and disjoint CUDA 12 plugin from PyPI. Unsupported platforms — macOS, Windows, Linux ARM64, ROCm, Metal — receive the pure-Python `ZwaanClient` sdist only.)*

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

Supported architectures on the native backend currently include **Qwen2 dense** (`F16`, `Q4_0`, `Q4_K_M`).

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
