# API Reference

Zwaan Inference exposes four public integration surfaces. None of the native paths require `libllama`, `libgomp`, or third-party Python dependencies.

| Surface | Canonical Spec | Header / Module | Stability |
| --- | --- | --- | --- |
| **Core C99 ABI (`v1`)** | [c-abi.md](c-abi.md) | [`include/zwaan_engine.h`](../../include/zwaan_engine.h) | Frozen at **`47` `ZWAAN_API` symbols** (`SOVERSION 1`) |
| **Optional Extension ABI** | [`include/README.md`](../../include/README.md) | [`include/zwaan_{encode,encdec,mm,spec,diffusion}.h`](../../include/) | Additive **`57` `ZWAAN_EXT_API` symbols** (`libzwaan_native_ext`) |
| **OpenAI-Compatible HTTP/SSE** | [../openai-compatibility.md](../openai-compatibility.md) | `rust/crates/zwaand/src/openai*.rs` | Strict allowlist; unsupported params fail closed (`400`) |
| **CLI, Python & `/api/*` HTTP** | [../guides/cli-python-http-reference.md](../guides/cli-python-http-reference.md) | [`zwaan/README.md`](../../zwaan/README.md), `rust/crates/zwaan-cli/` | Active (`NativeEngine`, `ZwaanClient`, `zwaan` CLI) |

## Contract Highlights

- **Zero backend type leakage:** `include/zwaan_engine.h` exposes opaque handles and POD structs only (verified in CI against `llama_`, `ggml_`, and `argus_` tokens).
- **Decoupled versioning:** Product SemVer (`0.1.1-alpha.1`) changes independently from C ABI `SOVERSION 1`.
- **Fail-closed HTTP gateway:** Native in-process `/v1/chat/completions` rejects unsupported fields (`tools`, `logprobs`, `top_logprobs`, `logit_bias`, non-`text` `response_format`) with HTTP `400` rather than silently dropping them.
- **Strict native separation:** Python `NativeEngine` and Rust `zwaan` never silently fall back from `--engine-backend native` to the optional reference adapter.

## Related Documents

- [c-abi.md](c-abi.md) — Core C99 ABI contracts, minimal example, and opt-in Z2 paged KV extensions
- [OpenAI Compatibility Matrix](../openai-compatibility.md) — Supported endpoints, Zwaan extensions, rejected fields, auth, and SSE usage accounting
- [CLI, Python, C99 ABI & HTTP Reference](../guides/cli-python-http-reference.md) — End-to-end command and client reference
- [`include/README.md`](../../include/README.md) — Header inventory and symbol counts
- [`zwaan/README.md`](../../zwaan/README.md) — Python package modules and `NativeEngine` / `ZwaanClient` overview
