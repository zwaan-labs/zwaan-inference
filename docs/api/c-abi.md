# Public C99 ABI Reference (`include/zwaan_engine.h`)

[`include/zwaan_engine.h`](../../include/zwaan_engine.h) is the single stable public native interface for Zwaan Inference (ABI v1, **`47` `zwaan_*` symbols** — `41` base + `5` Z2 paged KV + `1` Z3 read-only `zwaan_context_get_exec_stats`; decoupled from product release versions).

## Core Contracts

1. **Zero Third-Party Leakage:** No `llama_*`, `ggml_*`, or backend-private types appear in the public header.
2. **Versioned POD Structs:** Every parameter and output struct begins with `uint32_t struct_size` and `uint32_t abi_version` (`ZWAAN_ENGINE_ABI_VERSION = 1`). Initialize parameter structs via `zwaan_*_default_params()`. Mismatched versions or undersized structs return `ZWAAN_STATUS_ABI_MISMATCH`.
3. **Opaque Handle Ownership:**
   - `zwaan_engine_t` -> owns runtime and device discovery
   - `zwaan_model_t` -> owns immutable weights and tokenizer metadata
   - `zwaan_context_t` -> owns mutable KV/recurrent/staging execution state
   Destroy contexts before their parent model, and models before their parent engine. Freeing `NULL` is a safe no-op.
4. **Borrowed Logits Lifetime:** `zwaan_logits_view_t.data` is borrowed from the context and valid **only** until the next mutating call (`zwaan_eval_*`, `zwaan_kv_rollback`, `zwaan_kv_migrate_seq`, `zwaan_context_reset`, `zwaan_context_free`). Never write to or free `data`.
5. **Thread Safety:**
   - `zwaan_engine_t` and immutable `zwaan_model_t` are safe to share across threads.
   - `zwaan_context_t` requires external serialization per context (`Send + !Sync` in Rust), while independent contexts run concurrently.
   - `zwaan_context_cancel()` and `zwaan_context_reset_cancel()` are lock-free and safe from any thread.
   - `zwaan_context_set_abort_callback()` enforces a teardown barrier before returning so `user_data` lifetime is deterministic.
6. **Exception Firewall & Context Invalidation:**
   - No C++ exception ever crosses the ABI boundary.
   - Unrecoverable mid-prefill abort/state faults mark the context invalid (`zwaan_context_is_invalid(ctx) == true`), causing subsequent evaluations to return `ZWAAN_STATUS_CONTEXT_INVALID` until the caller destroys and recreates the context.

## Minimal C99 Example

```c
#include "zwaan_engine.h"
#include <stdio.h>

int main(void) {
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    ep.quiet_logs = true;

    zwaan_engine_t *engine = NULL;
    if (zwaan_engine_create(&ep, &engine) != ZWAAN_STATUS_OK) {
        fprintf(stderr, "init failed: %s\n", zwaan_last_error_message());
        return 1;
    }

    zwaan_engine_capabilities_t caps = { sizeof(caps), ZWAAN_ENGINE_ABI_VERSION, 0, 0, {0}, {0} };
    if (zwaan_engine_get_capabilities(engine, &caps) == ZWAAN_STATUS_OK) {
        printf("impl=%s backend=%s\n", caps.implementation_name, caps.backend_name);
    }

    zwaan_engine_free(engine);
    return 0;
}
```

## Opt-In Paged KV Extensions (`v0.1.0-alpha.4`, Additive ABI v1)

All `41` prior symbols and struct layouts remain unchanged. Five additive symbols enable opt-in paged KV (`paged_kv=false` remains default):

- `zwaan_paged_kv_default_params()` — returns default-initialized `zwaan_paged_kv_params_t`.
- `zwaan_context_create_paged(model, ctx_params, paged_params, out_ctx)` — validates `struct_size` / `abi_version` before dereferencing `paged_params`.
- `zwaan_seq_fork_prefix(ctx, src_seq_id, dst_seq_id, prefix_len, out_reused_tokens)` — **explicit** sequence-to-sequence prefix fork (`prefix_len == -1` forks the full source length). Does **not** expose automatic cross-request prefix caching on the public C ABI.
- `zwaan_kv_get_paged_stats(ctx, out_stats)` — distinguishes `logical_kv_bytes`, live block occupancy (`physical_kv_bytes_used`), and total backing tier reservation (`gpu_bytes_total`, `host_bytes_total`, including rotation buffers).
- `zwaan_kv_migrate_seq(ctx, seq_id, target_tier)` — **strictly synchronous** migration (`0 = host`, `1 = gpu`); blocks until transfer and checksum verification finish before returning, and invalidates borrowed logits on success.

In Python, `NativeModel.create_context(..., paged_kv=PagedKvParams(...))` (`PagedKvParams` re-exported from `zwaan` since `9e5c69e..90dd94a`, also in `zwaan.native`) and `NativeContext.{seq_fork_prefix, kv_migrate_seq, paged_kv_stats, exec_stats}` wrap these extensions. Each guards with `hasattr` so loading an older shared library raises `NativeEngineError` cleanly. *(Note: `zwaan_context_get_exec_stats` is the 47th symbol, added in Z3 `v0.1.0-alpha.5`. Optional encoder/encdec/multimodal/speculative/diffusion APIs ship separately in unified `libzwaan_native_ext` — **`57/57` additive `T zwaan_*` exports**, zero `libllama`/`libmtmd`/`libgomp`/`libpython`/`liburing`, verified by `tests/cpp/test_zwaan_ext_c99_abi.c`, leaving `include/zwaan_engine.h` frozen at `47/47`.)*
