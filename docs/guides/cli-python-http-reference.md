# Installation, CLI, Python, C99 ABI & HTTP Serving Reference

> **Current pre-release:** `v0.1.1-alpha.1` (PyPI `0.1.1a1`), built on `v0.1.0-beta.6` over unmodified GGML `1579b02` (`0` GGML patches). Frozen core C99 ABI v1 (`47` symbols) + optional `libzwaan_native_ext` (`57` symbols). Defaults: `--engine inprocess --engine-backend native`.
>
> Related guides: [Quickstart](../getting-started/quickstart.md) · [Building from Source](../installation/building-from-source.md) · [Windows](../installation/windows.md) · [macOS](../installation/macos.md) · [C99 ABI Details](../api/c-abi.md) · [OpenAI Compatibility](../openai-compatibility.md).

---

## 1. Installation Quickstart

| Platform / Channel | Install Command | Verification Scope |
| --- | --- | --- |
| **Linux `x86_64` CPU wheel** | `pip install --pre "zwaan-inference==0.1.1a1"` (zero Python deps, zero `libllama`, zero `libgomp`, `0` GGML patches) | Physically verified (`x86_64` CPU) |
| **Linux `x86_64` CUDA 12.8 plugin** | `pip install --pre "zwaan-inference[cuda]==0.1.1a1"` (installs `zwaan-inference-cuda==0.1.1a1` + `nvidia-cuda-runtime-cu12` / `nvidia-cublas-cu12`; requires CUDA 12–compatible host driver) | Physical `v0.1.0-beta.6`/`v0.1.1-alpha.1` runs used Colab Tesla T4 SM 7.5 (CUDA `13.0`); RTX 3050 Ti SM 8.6 verified on earlier builds |
| **Windows `x86_64` portable ZIPs** | GitHub Releases CPU / CUDA 12.8 ZIPs (`vc_redist.x64.exe` + external NVIDIA driver + CUDA 12.8 DLLs) | CPU hosted CI only; CUDA 12.8 ZIP compile-only CI; physical test covers `v0.1.0-beta.2` SM 8.6 `Qwen2.5-0.5B` only |
| **macOS `arm64`/`x86_64` `.tar.gz`** | Unsigned, un-notarized GitHub Releases archives | Hosted CI CPU only; physical Mac and Metal are untested |
| **From source (native-only)** | `cargo build --manifest-path rust/Cargo.toml --release --bins && ./scripts/install_zwaan.sh` (or CMake `-DZWAAN_BUILD_REFERENCE=OFF`) | Physically verified (Linux `x86_64`) |

---

## 2. `zwaan` CLI Reference

All `16` subcommands from `rust/crates/zwaan-cli/src/cli.rs`:

| Subcommand | Purpose & Key Flags |
| --- | --- |
| `zwaan start` | Launch `zwaand` (defaults: `--engine inprocess --engine-backend native`; key flags: `--model`, `--host`, `--port`, `--backend-port`, `--num-ctx`, `--kv-cache-type`, `--vram-profile`, `--vram-reserve-mib`, `--p3-buffers`, `--load-mode`, `--lazy-mode`, `--no-host`, `--ubatch-size`, `--voc-dir`, `--cuda-graph-ext`, `--adaptive-mtp`, `--decode-profile`, `--p3-unrepack-threads`, `--p3-coalesce`, `--dynamic-k-policy`, `--device`, `--gpu-device`, `--ngl`, `--no-vision`, `--tuning-mode`, `--quality-mode`, `--allow-remote`, `--api-token`, `--poll-secs`, `--wait`, `--wait-timeout`, `--foreground`, `--engine`, `--engine-backend`). |
| `zwaan stop` / `restart` | Stop or restart the running daemon cleanly. |
| `zwaan status [--json]` | Live daemon, backend, and hardware telemetry status. |
| `zwaan plan` | Explainable VRAM/RAM/PSI/cgroup placement & budget simulation (`--model`, `--adaptive`, `--probe-ddr`, `--pcie-h2d-gbs`, `--target-decode-tok-s`, `--num-ctx`, `--kv-cache-type`, `--vram-reserve-mib`, `--ngl`, `--device`, `--json`). |
| `zwaan tune` | Hardware DDR/PCIe calibration (`--model`, `--mode safe\|fast\|comprehensive`, `--quality-mode exact\|balanced_kv\|fast_k`, `--num-ctx`, `--kv-cache-type`, `--vram-profile`, `--device`, `--no-vision`, `--store-path`, `--out`, `--json`). |
| `zwaan profile` | Fetch/reset Level-1/Level-2 decode profiler & expert stats (`--url`, `--api-token`, `--reset`, `--reset-expert-stats`, `--json`). |
| `zwaan bench` | Reproducible latency/throughput/parity benchmark (`--url`, `--api-token`, `--share`, `--hardware-only`, `--markdown`, `--model`, `--mode auto\|chat\|embeddings`, `--num-ctx`, `--kv-cache-type`, `--check-parity`, `--ks`, `--repeats`, `--warmups`, `--prompt-tokens`, `--gen-tokens`, `--thinking`, `--cache-prompt`, `--p3-sweep`, `--save-p3-profile`, `--load-mode`, `--out`, `--json`). Local-only — never uploads. |
| `zwaan replay` | Replay binary `ARGETRC v1` expert routing traces (`--train`, `--eval`, `--expert-mib`, `--profile-json`, `--budgets`, `--compute-overhead-mib`, `--out`). |
| `zwaan chat` | One-shot or interactive chat (`--engine inprocess\|subprocess`, `--engine-backend native\|reference`, `--model`, `--system`, `--temp`, `--max-tokens`, `--think`, `--routing`, `-k`/`--moe-top-k`, `--lora`, `--url`, `--api-token`). |
| `zwaan list` *(alias `ls`)* | List discovered local GGUF models (`--json`). |
| `zwaan ps [--json]` | Show running Zwaan processes and active loaded model. |
| `zwaan inspect <path>` | Safely inspect GGUF layout/tensors or NPZ metadata (`--shapes`, `--base-model`, `--json`). |
| `zwaan logs` | Tail daemon/backend logs (`--service all\|...`, `-n <lines>`). |
| `zwaan doctor` | Diagnose hardware, SIMD, GPU/D3cold, backend binaries, CUDA 12/13 DLLs, model, and config (`--model`, `--allow-wake`, `--json`). |
| `zwaan version [--json]` | Print Zwaan CLI and protocol version. |

---

## 3. Python API Reference

Package `zwaan` (`__version__ = "0.1.1a1"`, zero runtime dependencies — stdlib `ctypes` / `urllib` only). Public exports from `zwaan/__init__.py`:

- **In-process native runtime (`zwaan/native.py`, `_native_abi.py`, `_native_loader.py`):**
  - `NativeEngine` (context manager), `NativeModel`, `NativeContext`, `NativeEngineError`
  - `DeviceInfo`, `EngineCapabilities`, `ModelInfo`, `PagedKvParams` (also in `zwaan.native`), `SamplingParams`, `native_library_path()`
  - Full ctypes bindings covering all `47` core C99 ABI symbols.
- **HTTP/SSE client SDK (`zwaan/client.py`):**
  - `ZwaanClient`, `SseEvent`, `ZwaanClientError` (connects to `zwaand` OpenAI-compatible endpoints).

```python
from zwaan import NativeEngine, SamplingParams

with NativeEngine() as engine:
    with engine.load_model("/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf") as model:
        text = model.generate(
            "Summarize paged KV cache in two sentences.",
            max_tokens=64,
            sampling=SamplingParams(temperature=0.0),
        )
        print(text)
```

---

## 4. Native C99 ABI Reference

- **Header:** [`include/zwaan_engine.h`](../../include/zwaan_engine.h) — frozen **`47` `T zwaan_*` core symbols** (`libzwaan_native_engine`, `SOVERSION 1`). Optional encoder, multimodal, speculative, and diffusion APIs live separately in `libzwaan_native_ext` (`57` symbols).
- **Grouped core exports:**
  - Lifecycle & discovery (10): `zwaan_engine_{abi_version,create,default_params,discover_devices,free,get_capabilities}`, `zwaan_model_{default_params,free,get_info,load}`
  - Context & execution (15): `zwaan_context_{default_params,create,create_paged,free,cancel,reset,reset_cancel,is_invalid,set_abort_callback,get_exec_stats,get_logits_view,get_telemetry}`, `zwaan_eval_{batch,decode,prefill}`
  - KV & sequences (10): `zwaan_paged_kv_default_params`, `zwaan_kv_{get_paged_stats,migrate_seq,rollback,seq_pos_max}`, `zwaan_seq_{create,destroy,fork_prefix,reset,set_seed}`
  - Tokenizer, template & sampling (9): `zwaan_{tokenize,detokenize,token_is_eog,token_to_piece,apply_chat_template}`, `zwaan_sampling_{default_params,ex_default_params}`, `zwaan_sample_next{,_ex}`
  - Errors & status (3): `zwaan_{clear_last_error,last_error_message,status_name}`
- **Notes:** `zwaan_sample_next_ex` validates `base` POD fields unconditionally; `zwaan_context_get_telemetry` reports live `kv_mirror_cells` and `p3_*` stats; test-only corruption hooks stay out of production builds unless `ZWAAN_ENABLE_TEST_HOOKS` is explicitly enabled at build time. Full struct definitions: [`docs/api/c-abi.md`](../api/c-abi.md).

---

## 5. HTTP / OpenAI-Compatible Serving (`zwaand`)

Routes registered in `rust/crates/zwaand/src/api.rs`:

| Endpoint | Method | Notes |
| --- | --- | --- |
| `/v1/models`, `/v1/models/{model_id}` | `GET` | Loaded/available model metadata |
| `/v1/chat/completions` | `POST` | JSON + SSE streaming; in-process mode fails closed with HTTP `400` on unsupported OpenAI params and forwards penalties |
| `/v1/completions`, `/v1/embeddings` | `POST` | Text completions / embeddings (model capability gated) |
| `/api/status`, `/api/capabilities`, `/api/metrics`, `/metrics` | `GET` | Live telemetry, capabilities, JSON metrics, and Prometheus metrics |
| `/api/profile`, `/api/profile/reset` | `GET` / `POST` | Profiler controls |
| `/api/models`, `/api/models/switch`, `/api/models/unload` | `GET` / `POST` | List/load/switch/unload (`num_ctx < 4096` returns HTTP `400`) |
| `/api/loras` | `GET` / `POST` | Adapter inspection/selection (where supported by backend) |
| `/api/chat`, `/api/chat/stop` | `POST` | Native/proxy SSE chat stream & abort (`event: token` emits `{"content": d, "text": d}` in `inprocess_http.rs`; legacy `chat_proxy.rs` emits `{"text": c_tok}`) |
| `/health`, `/ready`, `/` | `GET` | Liveness, readiness, and lightweight index |

**Security & lifecycle notes:** Graceful `SIGTERM` draining is enabled in `zwaand`; Windows builds use CSPRNG `BCryptGenRandom` request IDs (not physically tested on Windows yet); remote binding requires `--allow-remote` plus an API bearer token (`ZWAAN_API_TOKEN`). Full API contract: [`docs/openai-compatibility.md`](../openai-compatibility.md).
