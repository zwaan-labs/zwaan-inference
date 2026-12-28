# Installation, CLI, Python, C99 ABI & HTTP Serving Reference (Z10-B.7 Items #3–#7)

> **Source baseline:** `0f5fc9d` (`0.1.0-beta.5` / PyPI `0.1.0b5` frozen; **`47/47` frozen core C99 ABI + `57/57` optional `libzwaan_native_ext` ABI**, `0` GGML patches post-`f43162f`). Defaults: `--engine inprocess --engine-backend native`.  
> Existing deep references: [Quickstart](../getting-started/quickstart.md) · [Building from Source](../installation/building-from-source.md) · [Windows](../installation/windows.md) · [macOS](../installation/macos.md) · [C99 ABI Details](../api/c-abi.md) · [OpenAI Compatibility](../openai-compatibility.md).

---

## 1. Installation Quickstart (#3)

| Platform / Channel | Install Command | Verification Label |
| --- | --- | --- |
| **Linux `x86_64` CPU wheel** | `pip install --pre "zwaan-inference==0.1.0b5"` (zero Python deps, `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `0` GGML patches post-`f43162f`; historical `beta.5` shipped `pr33386`) | `VERIFIED_REAL_MODEL` (`i5-11300H`) |
| **Linux `x86_64` CUDA 12.8 plugin** | `pip install --pre "zwaan-inference[cuda]==0.1.0b5"` (owns only `libggml-cuda.so`, external NVIDIA driver) | `VERIFIED_REAL_MODEL` (`SM86` local CUDA `13.5.79`); release CUDA `12.8` wheel `NOT_TESTED` locally |
| **Windows `x86_64` portable ZIPs** | GitHub Releases CPU / CUDA 12.8 ZIPs (`vc_redist.x64.exe` + external driver + CUDA 12.8 DLLs) | `beta.2` `SM86` Qwen2.5 `VERIFIED_REAL_MODEL`; Z6–Z10-B Windows changes `NOT_TESTED` physically |
| **macOS `arm64`/`x86_64` `.tar.gz`** | Unsigned, un-notarized GitHub Releases archives (hosted CI CPU; Metal compile-only) | Hosted CI CPU only; physical Mac / Metal `NOT_TESTED` |
| **From source (native-only)** | `cargo build --manifest-path rust/Cargo.toml --release --bins && ./scripts/install_zwaan.sh` (or CMake `-DZWAAN_BUILD_REFERENCE=OFF`) | `VERIFIED_REAL_MODEL` (Linux `x86_64`) |

---

## 2. `zwaan` CLI Reference (#4)

All `16` subcommands from `rust/crates/zwaan-cli/src/cli.rs`:

| Subcommand | Purpose & Key Flags |
| --- | --- |
| `zwaan start` | Launch `zwaand` (defaults: `--engine inprocess --engine-backend native`; key flags: `--model`, `--host`, `--port`, `--backend-port`, `--num-ctx`, `--kv-cache-type`, `--vram-profile`, `--vram-reserve-mib`, `--p3-buffers`, `--load-mode`, `--lazy-mode`, `--no-host`, `--ubatch-size`, `--voc-dir`, `--cuda-graph-ext`, `--adaptive-mtp`, `--decode-profile`, `--p3-unrepack-threads`, `--p3-coalesce`, `--dynamic-k-policy`, `--device`, `--gpu-device`, `--ngl`, `--no-vision`, `--tuning-mode`, `--quality-mode`, `--allow-remote`, `--api-token`, `--poll-secs`, `--wait`, `--wait-timeout`, `--foreground`, `--engine`, `--engine-backend`). |
| `zwaan stop` / `restart` | Stop or restart running daemon cleanly (SIGTERM drain handler hardened in Z10-B.1). |
| `zwaan status [--json]` | Live daemon, backend, and hardware telemetry status. |
| `zwaan plan` | Explainable VRAM/RAM/PSI/cgroup placement & budget simulation (`--model`, `--adaptive`, `--probe-ddr`, `--pcie-h2d-gbs`, `--target-decode-tok-s`, `--num-ctx`, `--kv-cache-type`, `--vram-reserve-mib`, `--ngl`, `--device`, `--json`). |
| `zwaan tune` | Hardware DDR/PCIe calibration (`--model`, `--mode safe\|fast\|comprehensive`, `--quality-mode exact\|balanced_kv\|fast_k`, `--num-ctx`, `--kv-cache-type`, `--vram-profile`, `--device`, `--no-vision`, `--store-path`, `--out`, `--json`). |
| `zwaan profile` | Fetch/reset Level-1/Level-2 decode profiler & expert stats (`--url`, `--api-token`, `--reset`, `--reset-expert-stats`, `--json`). |
| `zwaan bench` | Reproducible latency/throughput/parity bench (`--url`, `--api-token`, `--share`, `--hardware-only`, `--markdown`, `--model`, `--mode auto\|chat\|embeddings`, `--num-ctx`, `--kv-cache-type`, `--check-parity`, `--ks`, `--repeats`, `--warmups`, `--prompt-tokens`, `--gen-tokens`, `--thinking`, `--cache-prompt`, `--p3-sweep`, `--save-p3-profile`, `--load-mode`, `--out`, `--json`). Local-only — never uploads. |
| `zwaan replay` | Replay binary `ARGETRC v1` expert routing traces (`--train`, `--eval`, `--expert-mib`, `--profile-json`, `--budgets`, `--compute-overhead-mib`, `--out`). |
| `zwaan chat` | One-shot or interactive chat (`--engine inprocess\|subprocess`, `--engine-backend native\|reference`, `--model`, `--system`, `--temp`, `--max-tokens`, `--think`, `--routing`, `-k`/`--moe-top-k`, `--lora`, `--url`, `--api-token`). |
| `zwaan list` *(alias `ls`)* | List discovered local GGUF models (`--json`). |
| `zwaan ps [--json]` | Show running Zwaan processes and active loaded model. |
| `zwaan inspect <path>` | Safely inspect GGUF layout/tensors or NPZ metadata (`--shapes`, `--base-model`, `--json`). |
| `zwaan logs` | Tail daemon/backend logs (`--service all\|...`, `-n <lines>`). |
| `zwaan doctor` | Diagnose hardware, SIMD, GPU/D3cold, backend binaries, CUDA 12/13 DLLs, model, and config (`--model`, `--allow-wake`, `--json`). |
| `zwaan version [--json]` | Print Zwaan CLI and protocol version. |

---

## 3. Python API Reference (#5)

Package `zwaan` (`__version__ = "0.1.0b5"`, zero runtime dependencies — stdlib `ctypes` / `urllib` only). Public exports from `zwaan/__init__.py`:

- **In-process native runtime (`zwaan/native.py`, `_native_abi.py`, `_native_loader.py`):**
  - `NativeEngine` (context manager), `NativeModel`, `NativeContext`, `NativeEngineError`
  - `DeviceInfo`, `EngineCapabilities`, `ModelInfo` *(Z10-B.1 restored all 5 dropped `_ModelInfo` fields)*, `PagedKvParams` *(re-exported from `zwaan` since `9e5c69e..90dd94a`, also in `zwaan.native`)*, `SamplingParams`, `native_library_path()`
  - **C ABI ctypes parity:** `47/47` `T zwaan_*` exports mapped in Z10-B.1 (upgraded from `39/47`).
  - **Fixed in Z10-Final (`9e5c69e..90dd94a`):** `zwaan/native.py` missing `import os` (`load_model`/`create_context`) fixed with regression tests in `tests/test_import_hygiene.py`.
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

## 4. Native C99 ABI Reference (#6)

- **Header:** [`include/zwaan_engine.h`](../../include/zwaan_engine.h) — **frozen `47/47` `T zwaan_*` symbols** (`LC_ALL=C` exact match against `docs/measurements/z6-final-report/provenance/abi_symbols_47.txt`).
- **Grouped exports:**
  - Lifecycle & discovery (10): `zwaan_engine_{abi_version,create,default_params,discover_devices,free,get_capabilities}`, `zwaan_model_{default_params,free,get_info,load}`
  - Context & execution (15): `zwaan_context_{default_params,create,create_paged,free,cancel,reset,reset_cancel,is_invalid,set_abort_callback,get_exec_stats,get_logits_view,get_telemetry}`, `zwaan_eval_{batch,decode,prefill}`
  - KV & sequences (10): `zwaan_paged_kv_default_params`, `zwaan_kv_{get_paged_stats,migrate_seq,rollback,seq_pos_max}`, `zwaan_seq_{create,destroy,fork_prefix,reset,set_seed}`
  - Tokenizer, template & sampling (9): `zwaan_{tokenize,detokenize,token_is_eog,token_to_piece,apply_chat_template}`, `zwaan_sampling_{default_params,ex_default_params}`, `zwaan_sample_next{,_ex}`
  - Errors & status (3): `zwaan_{clear_last_error,last_error_message,status_name}`
- **Z10-B.1 hygiene:** `zwaan_sample_next_ex` validates `base` POD unconditionally; `zwaan_context_get_telemetry` returns live `kv_mirror_cells` and `p3_*` stats; `ZWAAN_ENABLE_TEST_HOOKS` removes `corrupt_seq_byte_for_test` from production `.so`s. Full struct definitions: [`docs/api/c-abi.md`](../api/c-abi.md).
- **Approval-gated (NOT shipped in `47` symbols):** `isolation_domain` HTTP prefix-cache wiring (`Z10B-27`), async migrate (`#1`), persistent KV manifest (`#31`).

---

## 5. HTTP / OpenAI-Compatible Serving (`zwaand`, #7)

Routes registered in `rust/crates/zwaand/src/api.rs`:

| Endpoint | Method | Notes |
| --- | --- | --- |
| `/v1/models`, `/v1/models/{model_id}` | `GET` | Loaded/available model metadata |
| `/v1/chat/completions` | `POST` | JSON + SSE streaming; in-process mode **fails closed HTTP `400`** on unsupported OpenAI params (`Z10B-31`) and forwards penalties |
| `/v1/completions`, `/v1/embeddings` | `POST` | Text completions / embeddings (model capability gated) |
| `/api/status`, `/api/capabilities`, `/api/metrics`, `/metrics` | `GET` | Live telemetry, capabilities, JSON metrics, and Prometheus metrics |
| `/api/profile`, `/api/profile/reset` | `GET` / `POST` | Profiler controls |
| `/api/models`, `/api/models/switch`, `/api/models/unload` | `GET` / `POST` | List/load/switch/unload (`num_ctx < 4096` returns HTTP **`400`**, `Z10B-13`) |
| `/api/loras` | `GET` / `POST` | Adapter inspection/selection (where supported by backend) |
| `/api/chat`, `/api/chat/stop` | `POST` | Native/proxy SSE chat stream & abort (`event: token` emits `{"content": d, "text": d}` in `inprocess_http.rs:723` since `0e3a4e3`; legacy `chat_proxy.rs:591` emits `{"text": c_tok}`) |
| `/health`, `/ready`, `/` | `GET` | Liveness, readiness, and lightweight index |

**Hardening notes (Z10-B.1):** `SIGTERM` graceful drain fixed (`zwaand/src/main.rs`), Windows CSPRNG `BCryptGenRandom` request IDs (`request_id.rs`, Windows compile `NOT_TESTED` on Linux), `auth.rs` documentation aligned with code (optional bearer SHA-256 auth; bind loopback unless `--allow-remote` + token). Full API contract: [`docs/openai-compatibility.md`](../openai-compatibility.md).
