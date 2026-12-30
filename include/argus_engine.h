/*
 * DEPRECATED TRANSITIONAL COMPATIBILITY HEADER — legacy ARGUS C ABI v1.
 *
 * Active Zwaan consumers MUST include `zwaan_engine.h` and link against
 * `libzwaan_native_engine.so` (`zwaan_*` symbols). This header is retained
 * strictly for legacy `argus_*` binary/source compatibility when built with
 * `-DZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON`.
 * Scheduled for removal in R5; no new features will be added.
 *
 * Original Design Contracts:
 *
 * Design Contracts:
 * 1. Backend Independence:
 *    Zero llama_* or ggml_* types appear anywhere in this header. All backend
 *    implementations (G1 llama_ref_engine, G3+ native ARGUS runtime) sit strictly
 *    behind opaque handles and versioned POD structs.
 *
 * 2. ABI Versioning & Struct Compatibility:
 *    Every POD struct begins with `uint32_t struct_size` and `uint32_t abi_version`.
 *    Callers MUST initialize structs via `argus_*_default_params()` or set both
 *    fields to `sizeof(T)` and `ARGUS_ENGINE_ABI_VERSION`. Calls with mismatched
 *    `abi_version` or undersized `struct_size` return `ARGUS_STATUS_ABI_MISMATCH`.
 *
 * 3. Memory Ownership & Handle Hierarchy:
 *    `argus_engine_t` -> owns runtime/device discovery.
 *    `argus_model_t`  -> owns immutable loaded weights & tokenizer metadata.
 *    `argus_context_t`-> owns mutable execution state (KV, recurrent, P3 staging).
 *    Callers MUST destroy all contexts before their parent model, and all models
 *    before their parent engine. Destroying a NULL handle is a safe no-op.
 *    Caller-allocated output buffers are never freed by ARGUS.
 *
 * 4. Borrowed Logits Lifetime:
 *    `argus_logits_view_t.data` is an engine-owned host pointer borrowed from the
 *    context. It remains valid ONLY until the next mutating call on that context
 *    (`argus_eval_prefill`, `argus_eval_decode`, `argus_eval_batch`,
 *    `argus_kv_rollback`, `argus_context_reset`, `argus_context_free`).
 *    Callers MUST NOT write to or free `data`.
 *
 * 5. Thread Safety:
 *    - `argus_engine_t`: thread-safe for concurrent device discovery & model loads.
 *    - `argus_model_t`: immutable after load; safe for concurrent read-sharing across
 *      independent `argus_context_t` instances on separate threads.
 *    - `argus_context_t`: NOT thread-safe for concurrent execution on the SAME context
 *      (caller must serialize `eval_*`/`kv_*`/`reset` per context). Independent
 *      contexts execute concurrently without colliding.
 *    - `argus_context_cancel()` and `argus_context_reset_cancel()`: lock-free and safe
 *      to invoke from any thread while another thread executes `eval_*` on the context.
 *    - `argus_context_set_abort_callback()`: thread-safe teardown barrier; clearing or
 *      replacing the callback blocks until any in-flight callback invocation finishes.
 *      `user_data` MUST remain valid until the callback is cleared or context is freed.
 *
 * 6. Error Ownership & Exception Firewall:
 *    No C++ exception may ever cross this C ABI boundary. Every function returns an
 *    `argus_status_t`. `argus_last_error_message()` returns a thread-local null-terminated
 *    UTF-8 diagnostic string valid until the next `argus_*` call on the same thread.
 *
 * 7. Context Invalidation:
 *    If a mid-prefill abort or partial failure cannot roll back recurrent/KV state
 *    cleanly, the context is marked invalid (`argus_context_is_invalid(ctx) == true`),
 *    refuses all subsequent eval calls with `ARGUS_STATUS_CONTEXT_INVALID`, and MUST
 *    be destroyed and recreated by the caller.
 */

#ifndef ARGUS_ENGINE_H
#define ARGUS_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(ARGUS_ENGINE_BUILD)
#    define ARGUS_API __declspec(dllexport)
#  else
#    define ARGUS_API __declspec(dllimport)
#  endif
#else
#  define ARGUS_API __attribute__((visibility("default")))
#endif

#define ARGUS_ENGINE_ABI_VERSION 1u

/* Opaque handles */
typedef struct argus_engine  argus_engine_t;
typedef struct argus_model   argus_model_t;
typedef struct argus_context argus_context_t;

typedef int32_t argus_token_t;
typedef int32_t argus_pos_t;
typedef int32_t argus_seq_id_t;

/* Abort callback: return true to cancel in-flight prefill/decode execution. */
typedef bool (*argus_abort_callback_fn)(void * user_data);

typedef enum argus_status {
    ARGUS_STATUS_OK                 = 0,
    ARGUS_STATUS_INVALID_ARGUMENT   = 1,
    ARGUS_STATUS_INVALID_HANDLE     = 2,
    ARGUS_STATUS_ABI_MISMATCH       = 3,
    ARGUS_STATUS_OUT_OF_MEMORY      = 4,
    ARGUS_STATUS_ADMISSION_REJECTED = 5,
    ARGUS_STATUS_CANCELLED          = 6,
    ARGUS_STATUS_CONTEXT_INVALID    = 7,
    ARGUS_STATUS_UNSUPPORTED        = 8,
    ARGUS_STATUS_BUFFER_TOO_SMALL   = 9,
    ARGUS_STATUS_INTERNAL_ERROR     = 10,
} argus_status_t;

typedef enum argus_kv_dtype {
    ARGUS_KV_DTYPE_AUTO = 0,
    ARGUS_KV_DTYPE_F32  = 1,
    ARGUS_KV_DTYPE_F16  = 2,
    ARGUS_KV_DTYPE_BF16 = 3,
    ARGUS_KV_DTYPE_Q8_0 = 4,
    ARGUS_KV_DTYPE_Q5_0 = 5,
    ARGUS_KV_DTYPE_Q5_1 = 6,
    ARGUS_KV_DTYPE_Q4_0 = 7,
    ARGUS_KV_DTYPE_Q4_1 = 8,
} argus_kv_dtype_t;

typedef enum argus_load_mode {
    ARGUS_LOAD_MODE_AUTO = 0,
    ARGUS_LOAD_MODE_MMAP = 1,
    ARGUS_LOAD_MODE_NONE = 2,
} argus_load_mode_t;

typedef enum argus_lazy_mode {
    ARGUS_LAZY_MODE_AUTO = 0,
    ARGUS_LAZY_MODE_ON   = 1,
    ARGUS_LAZY_MODE_OFF  = 2,
} argus_lazy_mode_t;

typedef enum argus_prefill_mode {
    ARGUS_PREFILL_MODE_AUTO           = 0,
    ARGUS_PREFILL_MODE_BATCH_MAJOR    = 1,
    ARGUS_PREFILL_MODE_LAYER_MAJOR_P3 = 2,
} argus_prefill_mode_t;

typedef enum argus_device_kind {
    ARGUS_DEVICE_CPU            = 0,
    ARGUS_DEVICE_DISCRETE_GPU   = 1,
    ARGUS_DEVICE_INTEGRATED_UMA = 2,
} argus_device_kind_t;

typedef enum argus_backend_kind {
    ARGUS_BACKEND_KIND_CPU     = 0,
    ARGUS_BACKEND_KIND_CUDA    = 1,
    ARGUS_BACKEND_KIND_ROCM    = 2,
    ARGUS_BACKEND_KIND_VULKAN  = 3,
    ARGUS_BACKEND_KIND_METAL   = 4,
    ARGUS_BACKEND_KIND_UNKNOWN = 5,
} argus_backend_kind_t;

/* Capability bitmask returned by argus_engine_get_capabilities(). */
enum argus_capability_bits {
    ARGUS_CAP_P3_LAYER_MAJOR    = (1u << 0),
    ARGUS_CAP_P3_ASYNC_DMA      = (1u << 1),
    ARGUS_CAP_KV_HOST_MIRROR    = (1u << 2),
    ARGUS_CAP_FLASH_ATTN        = (1u << 3),
    ARGUS_CAP_TOKENIZER         = (1u << 4),
    ARGUS_CAP_CHAT_TEMPLATE     = (1u << 5),
    ARGUS_CAP_ADAPTIVE_MTP      = (1u << 6),
    ARGUS_CAP_VOC_GATE          = (1u << 7),
    ARGUS_CAP_MID_PREFILL_ABORT = (1u << 8),
};

/* ---------- Versioned POD Structs ---------- */

typedef struct argus_engine_params {
    uint32_t struct_size;
    uint32_t abi_version;
    bool     quiet_logs;     /* suppress verbose backend init chatter when true */
    bool     enable_timing;  /* enable fine-grained adapter instrumentation (default false for release) */
    uint8_t  _pad[2];
} argus_engine_params_t;

typedef struct argus_engine_capabilities {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t capability_flags;
    uint32_t _pad;
    char     implementation_name[64]; /* e.g. "llama_ref_engine" in G1, "argus_native" in G3+ */
    char     backend_name[32];        /* e.g. "cuda", "rocm", "vulkan", "cpu" */
} argus_engine_capabilities_t;

typedef struct argus_device_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device_kind;          /* argus_device_kind_t */
    uint32_t backend_kind;         /* argus_backend_kind_t */
    bool     supports_async;
    bool     supports_events;
    bool     supports_pinned_host;
    bool     supports_p3_async_dma;
    uint64_t free_vram_bytes;      /* dynamic availability at discovery time */
    uint64_t total_vram_bytes;
    char     pci_bus_id[32];       /* canonical lowercase "dddd:bb:dd.f" or empty */
    char     name[128];
} argus_device_info_t;

typedef struct argus_model_params {
    uint32_t              struct_size;
    uint32_t              abi_version;
    int32_t               n_gpu_layers;          /* 0 = CPU only, >= n_layers = full offload */
    int32_t               n_cpu_moe;             /* >= 0 overrides blk.[0..n_cpu_moe-1].ffn_*_exps=CPU; <0 = none */
    uint32_t              load_mode;             /* argus_load_mode_t */
    uint32_t              lazy_mode;             /* argus_lazy_mode_t */
    bool                  no_host;               /* allow CPU_REPACK / disable pinned host copy when load_mode=NONE */
    bool                  use_mlock;
    uint8_t               _pad[2];
    const char *          pci_bus_id;            /* optional canonical PCI bus ID to pin physical GPU */
    const char * const *  tensor_overrides;      /* optional array of "<regex>=CPU" override strings */
    size_t                n_tensor_overrides;
} argus_model_params_t;

typedef struct argus_model_info {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  vocab_size;
    int32_t  n_layers;
    int32_t  n_embd;
    int32_t  n_ctx_train;
    int32_t  n_experts;
    int32_t  n_experts_used;
    int32_t  bos_token;
    int32_t  eos_token;
    bool     has_chat_template;
    bool     has_recurrent_state;
    bool     has_sparse_indexer;
    bool     has_per_layer_embd;
    uint64_t model_size_bytes;
    char     arch_name[64];
} argus_model_info_t;

typedef struct argus_context_params {
    uint32_t     struct_size;
    uint32_t     abi_version;
    uint32_t     n_ctx;
    uint32_t     n_batch;           /* 0 = n_ctx */
    uint32_t     n_ubatch;          /* 0 = 512 */
    uint32_t     n_seq_max;         /* >= 1 */
    int32_t      n_threads;         /* decode threads */
    int32_t      n_threads_batch;   /* prefill threads */
    bool         kv_offload;        /* true = GPU KV, false = host KV (-nkvo + S1/K1 tiers) */
    bool         flash_attn;
    bool         force_ubatch;      /* true = disable dynamic ubatch cap */
    bool         p3_log;
    uint32_t     kv_type_k;         /* argus_kv_dtype_t */
    uint32_t     kv_type_v;         /* argus_kv_dtype_t */
    uint32_t     prefill_mode;      /* argus_prefill_mode_t */
    uint32_t     p3_buffers;        /* 0 = auto (G0.4 dynamic admission), 1 = single, 2 = double */
    uint32_t     p3_min_tokens;     /* 0 = auto policy */
    uint32_t     p3_chunk_mib;      /* 0 = default (2 MiB), else 1..16 */
    uint64_t     vram_margin_bytes; /* 0 = dynamic G0.4 floor, >0 = explicit user margin */
    uint64_t     ram_reserve_bytes; /* 0 = dynamic G0.4 reserve, >0 = explicit user reserve */
    bool         argus_auto;        /* enables calibrated S1/K1/P3/hetero autonomous levers */
    bool         dynamic_ram;
    bool         rs_gpu_opt;
    bool         idx_gpu_opt;
    bool         moe_split_opt;
    bool         adaptive_mtp;      /* opt-in, zero hot-path overhead when false */
    uint8_t      _pad[2];
    const char * pci_bus_id;        /* optional canonical PCI bus ID (matches model GPU) */
    const char * p3_min_tokens_by_k;/* optional calibrated curve e.g. "2:900,4:512,8:288" */
} argus_context_params_t;

typedef struct argus_batch_view {
    uint32_t               struct_size;
    uint32_t               abi_version;
    const argus_token_t *  tokens;      /* length n_tokens */
    const argus_pos_t *    positions;   /* length n_tokens */
    const argus_seq_id_t * seq_ids;     /* length n_tokens (NULL -> all seq 0) */
    const uint8_t *        logits_mask; /* length n_tokens (NULL -> last token only) */
    size_t                 n_tokens;
} argus_batch_view_t;

typedef struct argus_logits_view {
    uint32_t      struct_size;
    uint32_t      abi_version;
    const float * data;       /* borrowed host pointer owned by context; NEVER free */
    int32_t       vocab_size;
    uint32_t      _pad;
    uint64_t      generation; /* increments on every eval/rollback/reset */
} argus_logits_view_t;

typedef struct argus_sampling_params {
    uint32_t struct_size;
    uint32_t abi_version;
    float    temperature;     /* <= 0.0f => deterministic greedy argmax */
    int32_t  top_k;           /* <= 0 => disabled; 1 => greedy */
    float    top_p;           /* >= 1.0f => disabled */
    float    min_p;           /* <= 0.0f => disabled */
    float    repeat_penalty;  /* <= 1.0f => disabled */
    int32_t  repeat_last_n;   /* number of recent tokens considered for repeat_penalty */
    uint32_t seed;
    uint32_t _pad;
} argus_sampling_params_t;

typedef struct argus_chat_message {
    const char * role;        /* e.g. "system", "user", "assistant" */
    const char * content;
} argus_chat_message_t;

typedef struct argus_telemetry {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t eval_prefill_calls;
    uint64_t eval_decode_calls;
    uint64_t tokens_prefilled;
    uint64_t tokens_decoded;
    uint64_t last_eval_us;
    uint64_t last_logits_view_us;
    uint64_t last_cancel_us;
    uint64_t kv_mirror_cells;
    uint64_t kv_total_cells;
    uint64_t p3_calls;
    uint64_t p3_arena_bytes;
    int32_t  p3_buffers_active;
    bool     p3_ready;
    bool     context_invalid;
    uint8_t  _pad[2];
    uint64_t vram_free_bytes;
    uint64_t vram_total_bytes;
} argus_telemetry_t;

/* ---------- Default Initializers ---------- */

ARGUS_API argus_engine_params_t   argus_engine_default_params(void);
ARGUS_API argus_model_params_t    argus_model_default_params(void);
ARGUS_API argus_context_params_t  argus_context_default_params(void);
ARGUS_API argus_sampling_params_t argus_sampling_default_params(void);

/* ---------- Diagnostics & Error Handling ---------- */

ARGUS_API uint32_t     argus_engine_abi_version(void);
ARGUS_API const char * argus_status_name(argus_status_t status);
ARGUS_API const char * argus_last_error_message(void);
ARGUS_API void         argus_clear_last_error(void);

/* ---------- Engine Lifecycle & Discovery ---------- */

ARGUS_API argus_status_t argus_engine_create(
    const argus_engine_params_t * params,
    argus_engine_t **             out_engine);

ARGUS_API void argus_engine_free(argus_engine_t * engine);

ARGUS_API argus_status_t argus_engine_get_capabilities(
    const argus_engine_t *        engine,
    argus_engine_capabilities_t * out_caps);

ARGUS_API argus_status_t argus_engine_discover_devices(
    const argus_engine_t * engine,
    argus_device_info_t *  out_devices,
    size_t                 max_devices,
    size_t *               out_count);

/* ---------- Model Lifecycle & Metadata ---------- */

ARGUS_API argus_status_t argus_model_load(
    argus_engine_t *             engine,
    const char *                 model_path,
    const argus_model_params_t * params,
    argus_model_t **             out_model);

ARGUS_API void argus_model_free(argus_model_t * model);

ARGUS_API argus_status_t argus_model_get_info(
    const argus_model_t * model,
    argus_model_info_t *  out_info);

/* ---------- Context Lifecycle, Cancellation & KV Control ---------- */

ARGUS_API argus_status_t argus_context_create(
    argus_model_t *                model,
    const argus_context_params_t * params,
    argus_context_t **             out_ctx);

ARGUS_API void argus_context_free(argus_context_t * ctx);

ARGUS_API bool argus_context_is_invalid(const argus_context_t * ctx);

ARGUS_API argus_status_t argus_context_reset(argus_context_t * ctx);

/* Lock-free atomic cancel trigger (safe from any thread while eval_* runs). */
ARGUS_API void argus_context_cancel(argus_context_t * ctx);
ARGUS_API void argus_context_reset_cancel(argus_context_t * ctx);

/* Synchronous callback registration/clearing with teardown barrier. */
ARGUS_API argus_status_t argus_context_set_abort_callback(
    argus_context_t *       ctx,
    argus_abort_callback_fn callback,
    void *                  user_data);

/* Remove KV/recurrent state for seq_id in [pos_min, pos_max) (-1 = unbounded). */
ARGUS_API argus_status_t argus_kv_rollback(
    argus_context_t * ctx,
    argus_seq_id_t    seq_id,
    argus_pos_t       pos_min,
    argus_pos_t       pos_max);

ARGUS_API argus_status_t argus_kv_seq_pos_max(
    const argus_context_t * ctx,
    argus_seq_id_t          seq_id,
    argus_pos_t *           out_pos);

/* ---------- Coarse-Grained Execution & Logits ---------- */

ARGUS_API argus_status_t argus_eval_prefill(
    argus_context_t *     ctx,
    argus_seq_id_t        seq_id,
    const argus_token_t * tokens,
    size_t                n_tokens,
    argus_pos_t           pos_start,
    bool                  compute_last_logits);

ARGUS_API argus_status_t argus_eval_decode(
    argus_context_t * ctx,
    argus_seq_id_t    seq_id,
    argus_token_t     token,
    argus_pos_t       pos,
    bool              compute_logits);

ARGUS_API argus_status_t argus_eval_batch(
    argus_context_t *          ctx,
    const argus_batch_view_t * batch);

/* Borrowed zero-copy host view of output logits (output_index = -1 => last output). */
ARGUS_API argus_status_t argus_context_get_logits_view(
    const argus_context_t * ctx,
    int32_t                 output_index,
    argus_logits_view_t *   out_view);

/* Backend-independent sampling directly from borrowed logits. */
ARGUS_API argus_status_t argus_sample_next(
    argus_context_t *               ctx,
    int32_t                         output_index,
    const argus_sampling_params_t * params,
    const argus_token_t *           recent_tokens,
    size_t                          n_recent_tokens,
    argus_token_t *                 out_token);

ARGUS_API argus_status_t argus_context_get_telemetry(
    const argus_context_t * ctx,
    argus_telemetry_t *     out_telemetry);

/* ---------- Tokenizer & Chat Template (Swappable in G3) ---------- */

ARGUS_API argus_status_t argus_tokenize(
    const argus_model_t * model,
    const char *          text,
    size_t                text_len,
    bool                  add_special,
    bool                  parse_special,
    argus_token_t *       out_tokens,
    size_t                max_tokens,
    size_t *              out_n_tokens);

ARGUS_API argus_status_t argus_token_to_piece(
    const argus_model_t * model,
    argus_token_t         token,
    bool                  special,
    char *                out_buf,
    size_t                buf_size,
    size_t *              out_len);

ARGUS_API argus_status_t argus_detokenize(
    const argus_model_t * model,
    const argus_token_t * tokens,
    size_t                n_tokens,
    bool                  remove_special,
    bool                  unparse_special,
    char *                out_buf,
    size_t                buf_size,
    size_t *              out_len);

ARGUS_API bool argus_token_is_eog(
    const argus_model_t * model,
    argus_token_t         token);

ARGUS_API argus_status_t argus_apply_chat_template(
    const argus_model_t *        model,
    const char *                 tmpl_override,
    const argus_chat_message_t * messages,
    size_t                       n_messages,
    bool                         add_assistant,
    char *                       out_buf,
    size_t                       buf_size,
    size_t *                     out_len);

#ifdef __cplusplus
}
#endif

#endif /* ARGUS_ENGINE_H */
