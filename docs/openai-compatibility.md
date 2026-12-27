# Zwaan OpenAI-Compatible Gateway (`/v1/*`)

`zwaand` (default `http://127.0.0.1:8090`) exposes a scoped OpenAI-compatible HTTP gateway backed by the **default in-process native engine** (`--engine inprocess --engine-backend native`) or optional legacy managed `llama-server` (`--engine subprocess --engine-backend reference`), with **zero Python runtime dependencies**. "OpenAI-compatible" applies strictly to the endpoints, parameters, and error/usage semantics listed in this compatibility matrix — not the full OpenAI cloud API surface. *(Note: `POST /api/chat` SSE `event: token` emits `{"content": d, "text": d}` since `0e3a4e3` in-process and `{"text": c_tok}` on legacy subprocess proxy.)*

## 1. Supported Endpoints

| Endpoint | Method | Notes |
|---|---|---|
| `/v1/models` | `GET` | Lists the currently active local model in OpenAI `{"object": "list", "data": [...]}` format. |
| `/v1/models/{model_id}` | `GET` | Returns metadata for the active model or `404` (`model_not_found`). |
| `/v1/chat/completions` | `POST` | Full non-streaming JSON and streaming SSE (`data: {...}\n\n` + `data: [DONE]`). |
| `/v1/completions` | `POST` | Legacy prompt completion (streaming SSE + non-streaming). |
| `/v1/embeddings` | `POST` | Requires backend started with `--embeddings` (e.g. `embeddings: true` or VoC enabled). |

## 2. Supported Parameters

### `/v1/chat/completions`
- **Standard OpenAI:** `model`, `messages`, `stream`, `stream_options` (`{"include_usage": true|false}`), `tools`, `tool_choice`, `parallel_tool_calls`, `response_format` (`text`, `json_object`, `json_schema`), `stop`, `seed`, `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `logprobs`, `top_logprobs`, `reasoning_effort`, `n` (`1` only), `user`.
- **Zwaan Extensions (opt-in):** `zwaan_routing` (`fast` | `balanced` | `deep` | `hourglass` | `auto`; legacy alias `argus_routing` also accepted), `moe_top_k` (`0..=64`), `moe_top_k_layers`, `think_k`, `lora_id` (`-1` = base model, `>=0` = target adapter), `lora` (explicit per-request adapter scales), `enable_thinking`, `chat_template_kwargs`, `cache_prompt`, `voc`.

### `/v1/completions`
- **Standard OpenAI:** `model`, `prompt`, `stream`, `stream_options` (`include_usage`), `max_tokens`, `temperature`, `top_p`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `logprobs`, `echo`, `suffix`, `n` (`1` only), `best_of` (`1` only), `user`.
- **Zwaan Extensions:** `zwaan_routing` (or legacy `argus_routing`), `moe_top_k`, `moe_top_k_layers`, `lora_id`, `lora`, `cache_prompt`.

### `/v1/embeddings`
- **Standard OpenAI:** `model`, `input`, `encoding_format` (`float` | `base64`), `user`.
- **Zwaan Extensions:** `preserve_kv`, `moe_top_k`, `moe_top_k_layers`.

## 3. Explicitly Rejected / Unsupported Parameters (Zero Silent Drops)

Zwaan never silently ignores unknown or unsupported OpenAI fields. Requests containing any unsupported parameter receive **HTTP `400 Bad Request`** with OpenAI's error schema (`type: "invalid_request_error"`, `code: "unsupported_parameter"`, `param: "<name>"`):

| Parameter / Feature | Status | Reason |
|---|---|---|
| `tools`, `logprobs`, `top_logprobs`, `logit_bias`, `response_format` (non-`text`) in **in-process native** mode | Rejected (`400`) | `Z10B-31` fail-closed validation on native in-process `/v1/chat/completions` (supported only where the optional legacy subprocess backend exposes them). |
| `n != 1`, `best_of != 1` | Rejected (`400`) | Single-sequence request slot per call (`-np 1` applies only to legacy subprocess mode). |
| `dimensions` (`/v1/embeddings`) | Rejected (`400`) | Embedding dimensionality is fixed by the loaded GGUF model. |
| `functions`, `function_call` | Rejected (`400`) | Legacy deprecated schema; use `tools` and `tool_choice`. |
| `audio`, `modalities` (audio output) | Rejected (`400`) | Text/vision input only; audio output generation is unsupported. |
| `store`, `service_tier`, `prediction`, `web_search_options` | Rejected (`400`) | Cloud-only OpenAI API features. |
| Unknown top-level fields or unknown `stream_options` keys | Rejected (`400`) | Strict schema allowlist prevents silent misconfiguration. |
| `moe_top_k > 0`, `moe_top_k_layers`, or MoE-only `zwaan_routing` / `argus_routing` (`fast`/`balanced`/`deep`/`hourglass`) on non-MoE models | Rejected (`400`) | `code: "unsupported_for_model_architecture"` — MoE expert routing parameters are rejected on Dense, Hybrid-Dense, Pure-SSM, and Embedding models rather than silently dropped. |
| `/v1/audio/*`, `/v1/images/*`, `/v1/files`, `/v1/batches`, `/v1/assistants`, `/v1/responses` | Not exposed (`404`) | Outside local inference gateway scope. |

## 4. Security, Admission Control & Usage Accounting

- **No Admission-Control Bypass:** When `zwaand` manages `llama-server` (`--manage-backend`), it generates an ephemeral 256-bit random key in `<runtime_dir>/backend.key` (`0600`) and passes `--api-key-file` to `llama-server`. Direct calls to `http://127.0.0.1:8080/v1/*` (or `/completion`, `/embeddings`, `/lora-adapters`, `/props`, `/argus/*`) without the internal key are rejected with **`401 Unauthorized`**, guaranteeing all traffic traverses `zwaand`'s auth, queue, slot lock, and LoRA isolation.
- **Auth:** When `api_token` / `ZWAAN_API_TOKEN` is configured, all `/v1/*` endpoints require `Authorization: Bearer <token>` and return `401` (`authentication_error` / `invalid_api_key`) on failure. Binding non-loopback hosts requires `--allow-remote` + `api_token`. *(Note: `env.rs` parses `ZWAAN_*` only.)*
- **Backpressure & Isolation:** Bounded `max_queue_depth` returns `429` (`rate_limit_error` / `queue_full`) immediately when saturated. Requests serialize cleanly through `slot_lock`, enforce `request_timeout_secs` (`504`), abort immediately on client disconnect or `POST /api/chat/stop`, and invalidate KV prompt cache automatically whenever per-request LoRA signatures change.
- **Usage Accounting:** Non-streaming responses always include `usage: {prompt_tokens, completion_tokens, total_tokens}` (synthesized from upstream `timings` if omitted). Streaming responses with `stream_options: {"include_usage": true}` always emit a final usage chunk before `data: [DONE]`.

## 5. Client Example

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="local-or-configured-token")
resp = client.chat.completions.create(
    model="gemma-4-26B_q4_0-it",
    messages=[{"role": "user", "content": "Explain PCIe Gen3 x4 bandwidth in one sentence."}],
    seed=42,
    temperature=0.0,
    extra_body={"zwaan_routing": "fast"},
)
print(resp.choices[0].message.content, resp.usage)
```
