/*
 * Zwaan Inference Engine Public C ABI (v1)
 *
 * Design Contracts:
 * 1. Backend Independence:
 *    Zero third-party inference or tensor-library types appear anywhere in this
 *    header. All backend implementations (native runtime and temporary reference
 *    adapter) sit strictly behind opaque handles and versioned POD structs.
 *
 * 2. ABI Versioning & Struct Compatibility:
 *    Every POD struct begins with `uint32_t struct_size` and `uint32_t abi_version`.
 *    Callers MUST initialize structs via `zwaan_*_default_params()` or set both
 *    fields to `sizeof(T)` and `ZWAAN_ENGINE_ABI_VERSION`. Calls with mismatched
 *    `abi_version` or undersized `struct_size` return `ZWAAN_STATUS_ABI_MISMATCH`.
 *
 * 3. Memory Ownership & Handle Hierarchy:
 *    `zwaan_engine_t`  -> owns runtime and device discovery state.
 *    `zwaan_model_t`   -> owns immutable loaded weights and tokenizer metadata.
 *    `zwaan_context_t` -> owns mutable execution state (KV, recurrent, P3 staging).
 *    Callers MUST destroy all contexts before their parent model, and all models
 *    before their parent engine. Destroying a NULL handle is a safe no-op.
 *    Caller-allocated output buffers are never freed by Zwaan.
 *
 * 4. Borrowed Logits Lifetime:
 *    `zwaan_logits_view_t.data` is an engine-owned host pointer borrowed from the
 *    context. It remains valid ONLY until the next mutating call on that context
 *    (`zwaan_eval_prefill`, `zwaan_eval_decode`, `zwaan_eval_batch`,
 *    `zwaan_kv_rollback`, `zwaan_context_reset`, `zwaan_context_free`).
 *    Callers MUST NOT write to or free `data`.
 *
 * 5. Thread Safety:
 *    - `zwaan_engine_t`: thread-safe for concurrent device discovery and model loads.
 *    - `zwaan_model_t`: immutable after load; safe for concurrent read-sharing across
 *      independent `zwaan_context_t` instances on separate threads.
 *    - `zwaan_context_t`: NOT thread-safe for concurrent execution on the SAME context
 *      (caller must serialize `eval_*`/`kv_*`/`reset` per context). Independent
 *      contexts execute concurrently without colliding.
 *    - `zwaan_context_cancel()` and `zwaan_context_reset_cancel()`: lock-free and safe
 *      to invoke from any thread while another thread executes `eval_*` on the context.
 *    - `zwaan_context_set_abort_callback()`: thread-safe teardown barrier; clearing or
 *      replacing the callback blocks until any in-flight callback invocation finishes.
 *      `user_data` MUST remain valid until the callback is cleared or context is freed.
 *
 * 6. Error Ownership & Exception Firewall:
 *    No C++ exception may ever cross this C ABI boundary. Every function returns a
 *    `zwaan_status_t`. `zwaan_last_error_message()` returns a thread-local null-terminated
 *    UTF-8 diagnostic string valid until the next `zwaan_*` call on the same thread.
 *
 * 7. Context Invalidation:
 *    If a mid-prefill abort or partial failure cannot roll back recurrent/KV state
 *    cleanly, the context is marked invalid (`zwaan_context_is_invalid(ctx) == true`),
 *    refuses all subsequent eval calls with `ZWAAN_STATUS_CONTEXT_INVALID`, and MUST
 *    be destroyed and recreated by the caller.
 */

#ifndef ZWAAN_ENGINE_H
#define ZWAAN_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(ZWAAN_ENGINE_BUILD)
#    define ZWAAN_API __declspec(dllexport)
#  else
#    define ZWAAN_API __declspec(dllimport)
#  endif
#else
#  define ZWAAN_API __attribute__((visibility("default")))
#endif

/* Binary C ABI contract version (independent of product release versions). */
#define ZWAAN_ENGINE_ABI_VERSION 1u
/* Product release version string (distinct from ZWAAN_ENGINE_ABI_VERSION). */
#define ZWAAN_PRODUCT_VERSION "0.1.1-alpha.1"

/* Opaque handles */
typedef struct zwaan_engine  zwaan_engine_t;
typedef struct zwaan_model   zwaan_model_t;
typedef struct zwaan_context zwaan_context_t;

typedef int32_t zwaan_token_t;
typedef int32_t zwaan_pos_t;
typedef int32_t zwaan_seq_id_t;

/* Abort callback: return true to cancel in-flight prefill/decode execution. */
typedef bool (*zwaan_abort_callback_fn)(void * user_data);

typedef enum zwaan_status {
    ZWAAN_STATUS_OK                 = 0,
    ZWAAN_STATUS_INVALID_ARGUMENT   = 1,
    ZWAAN_STATUS_INVALID_HANDLE     = 2,
    ZWAAN_STATUS_ABI_MISMATCH       = 3,
    ZWAAN_STATUS_OUT_OF_MEMORY      = 4,
    ZWAAN_STATUS_ADMISSION_REJECTED = 5,
    ZWAAN_STATUS_CANCELLED          = 6,
    ZWAAN_STATUS_CONTEXT_INVALID    = 7,
    ZWAAN_STATUS_UNSUPPORTED        = 8,
    ZWAAN_STATUS_BUFFER_TOO_SMALL   = 9,
    ZWAAN_STATUS_INTERNAL_ERROR     = 10,
} zwaan_status_t;

typedef enum zwaan_kv_dtype {
    ZWAAN_KV_DTYPE_AUTO = 0,
    ZWAAN_KV_DTYPE_F32  = 1,
    ZWAAN_KV_DTYPE_F16  = 2,
    ZWAAN_KV_DTYPE_BF16 = 3,
    ZWAAN_KV_DTYPE_Q8_0 = 4,
    ZWAAN_KV_DTYPE_Q5_0 = 5,
    ZWAAN_KV_DTYPE_Q5_1 = 6,
    ZWAAN_KV_DTYPE_Q4_0 = 7,
    ZWAAN_KV_DTYPE_Q4_1 = 8,
} zwaan_kv_dtype_t;

typedef enum zwaan_load_mode {
    ZWAAN_LOAD_MODE_AUTO = 0,
    ZWAAN_LOAD_MODE_MMAP = 1,
    ZWAAN_LOAD_MODE_NONE = 2,
} zwaan_load_mode_t;

typedef enum zwaan_lazy_mode {
    ZWAAN_LAZY_MODE_AUTO = 0,
    ZWAAN_LAZY_MODE_ON   = 1,
    ZWAAN_LAZY_MODE_OFF  = 2,
} zwaan_lazy_mode_t;

typedef enum zwaan_prefill_mode {
    ZWAAN_PREFILL_MODE_AUTO           = 0,
    ZWAAN_PREFILL_MODE_BATCH_MAJOR    = 1,
    ZWAAN_PREFILL_MODE_LAYER_MAJOR_P3 = 2,
} zwaan_prefill_mode_t;

typedef enum zwaan_device_kind {
    ZWAAN_DEVICE_CPU            = 0,
    ZWAAN_DEVICE_DISCRETE_GPU   = 1,
    ZWAAN_DEVICE_INTEGRATED_UMA = 2,
} zwaan_device_kind_t;

typedef enum zwaan_backend_kind {
    ZWAAN_BACKEND_KIND_CPU     = 0,
    ZWAAN_BACKEND_KIND_CUDA    = 1,
    ZWAAN_BACKEND_KIND_ROCM    = 2,
    ZWAAN_BACKEND_KIND_VULKAN  = 3,
    ZWAAN_BACKEND_KIND_METAL   = 4,
    ZWAAN_BACKEND_KIND_UNKNOWN = 5,
} zwaan_backend_kind_t;

/* Capability bitmask returned by zwaan_engine_get_capabilities(). */
enum zwaan_capability_bits {
    ZWAAN_CAP_P3_LAYER_MAJOR    = (1u << 0),
    ZWAAN_CAP_P3_ASYNC_DMA      = (1u << 1),
    ZWAAN_CAP_KV_HOST_MIRROR    = (1u << 2),
    ZWAAN_CAP_FLASH_ATTN        = (1u << 3),
    ZWAAN_CAP_TOKENIZER         = (1u << 4),
    ZWAAN_CAP_CHAT_TEMPLATE     = (1u << 5),
    ZWAAN_CAP_ADAPTIVE_MTP      = (1u << 6),
    ZWAAN_CAP_VOC_GATE          = (1u << 7),
    ZWAAN_CAP_MID_PREFILL_ABORT = (1u << 8),
};

/* ---------- Versioned POD Structs ---------- */

typedef struct zwaan_engine_params {
    uint32_t struct_size;
    uint32_t abi_version;
    bool     quiet_logs;     /* suppress verbose backend init chatter when true */
    bool     enable_timing;  /* enable fine-grained adapter instrumentation (default false for release) */
    uint8_t  _pad[2];
} zwaan_engine_params_t;

typedef struct zwaan_engine_capabilities {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t capability_flags;
    uint32_t _pad;
    char     implementation_name[64]; /* e.g. "zwaan_native" or reference backend identifier */
    char     backend_name[32];        /* e.g. "cuda", "rocm", "vulkan", "cpu" */
} zwaan_engine_capabilities_t;

typedef struct zwaan_device_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device_kind;          /* zwaan_device_kind_t */
    uint32_t backend_kind;         /* zwaan_backend_kind_t */
    bool     supports_async;
    bool     supports_events;
    bool     supports_pinned_host;
    bool     supports_p3_async_dma;
    uint64_t free_vram_bytes;      /* dynamic availability at discovery time */
    uint64_t total_vram_bytes;
    char     pci_bus_id[32];       /* canonical lowercase "dddd:bb:dd.f" or empty */
    char     name[128];
} zwaan_device_info_t;

typedef struct zwaan_model_params {
    uint32_t              struct_size;
    uint32_t              abi_version;
    int32_t               n_gpu_layers;          /* 0 = CPU only, >= n_layers = full offload */
    int32_t               n_cpu_moe;             /* > 0 keeps all routed MoE experts model-wide on CPU mmap; <= 0 = offload to GPU */
    uint32_t              load_mode;             /* zwaan_load_mode_t */
    uint32_t              lazy_mode;             /* zwaan_lazy_mode_t */
    bool                  no_host;               /* allow CPU repack / disable pinned host copy when load_mode=NONE */
    bool                  use_mlock;
    uint8_t               _pad[2];
    const char *          pci_bus_id;            /* optional canonical PCI bus ID to pin physical GPU */
    const char * const *  tensor_overrides;      /* optional array of "<regex>=CPU" override strings */
    size_t                n_tensor_overrides;
} zwaan_model_params_t;

typedef struct zwaan_model_info {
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
} zwaan_model_info_t;

typedef struct zwaan_context_params {
    uint32_t     struct_size;
    uint32_t     abi_version;
    uint32_t     n_ctx;
    uint32_t     n_batch;           /* 0 = n_ctx */
    uint32_t     n_ubatch;          /* 0 = 512 */
    uint32_t     n_seq_max;         /* >= 1 */
    int32_t      n_threads;         /* decode threads */
    int32_t      n_threads_batch;   /* prefill threads */
    bool         kv_offload;        /* true = GPU KV, false = host KV */
    bool         flash_attn;
    bool         force_ubatch;      /* true = disable dynamic ubatch cap */
    bool         p3_log;
    uint32_t     kv_type_k;         /* zwaan_kv_dtype_t */
    uint32_t     kv_type_v;         /* zwaan_kv_dtype_t */
    uint32_t     prefill_mode;      /* zwaan_prefill_mode_t */
    uint32_t     p3_buffers;        /* 0 = auto (dynamic admission), 1 = single, 2 = double */
    uint32_t     p3_min_tokens;     /* 0 = auto policy */
    uint32_t     p3_chunk_mib;      /* 0 = default (2 MiB), else 1..16 */
    uint64_t     vram_margin_bytes; /* 0 = dynamic floor, >0 = explicit user margin */
    uint64_t     ram_reserve_bytes; /* 0 = dynamic reserve, >0 = explicit user reserve */
    bool         auto_policy;       /* enables calibrated autonomous memory/execution levers */
    bool         dynamic_ram;
    bool         rs_gpu_opt;
    bool         idx_gpu_opt;
    bool         moe_split_opt;
    bool         adaptive_mtp;      /* opt-in, zero hot-path overhead when false */
    uint8_t      _pad[2];
    const char * pci_bus_id;        /* optional canonical PCI bus ID (matches model GPU) */
    const char * p3_min_tokens_by_k;/* optional calibrated curve e.g. "2:900,4:512,8:288" */
} zwaan_context_params_t;

typedef struct zwaan_batch_view {
    uint32_t               struct_size;
    uint32_t               abi_version;
    const zwaan_token_t *  tokens;      /* length n_tokens */
    const zwaan_pos_t *    positions;   /* length n_tokens */
    const zwaan_seq_id_t * seq_ids;     /* length n_tokens (NULL -> all seq 0) */
    const uint8_t *        logits_mask; /* length n_tokens (NULL -> last token only) */
    size_t                 n_tokens;
} zwaan_batch_view_t;

typedef struct zwaan_logits_view {
    uint32_t      struct_size;
    uint32_t      abi_version;
    const float * data;       /* borrowed host pointer owned by context; NEVER free */
    int32_t       vocab_size;
    uint32_t      _pad;
    uint64_t      generation; /* increments on every eval/rollback/reset */
} zwaan_logits_view_t;

typedef struct zwaan_sampling_params {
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
} zwaan_sampling_params_t;

typedef struct zwaan_sampling_ex_params {
    uint32_t                struct_size;
    uint32_t                abi_version;
    zwaan_sampling_params_t base;
    float                   frequency_penalty;
    float                   presence_penalty;
    const zwaan_token_t *   stop_tokens;
    size_t                  n_stop_tokens;
    bool *                  out_stopped; /* optional: true if token is EOG or in stop_tokens */
} zwaan_sampling_ex_params_t;

typedef struct zwaan_chat_message {
    const char * role;        /* e.g. "system", "user", "assistant" */
    const char * content;
} zwaan_chat_message_t;

typedef struct zwaan_telemetry {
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
} zwaan_telemetry_t;

/* Opt-in Z2 heterogeneous paged KV configuration (additive ABI v1). */
typedef struct zwaan_paged_kv_params {
    uint32_t     struct_size;
    uint32_t     abi_version;
    uint32_t     block_size;          /* logical tokens per KV block (default 16) */
    uint32_t     gpu_blocks;          /* 0 = auto from n_ctx when GPU active */
    uint32_t     host_blocks;         /* 0 = auto from n_ctx (host tier) */
    bool         enable_prefix_cache;
    bool         use_pinned_host;
    bool         enable_checksums;
    uint8_t      _pad;
    uint32_t     max_cached_blocks;   /* 0 = bounded by physical slab capacity */
    uint32_t     _pad2;
    const char * model_revision;      /* optional */
    const char * adapter_id;          /* optional */
} zwaan_paged_kv_params_t;

typedef struct zwaan_paged_kv_stats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t block_size;
    uint32_t gpu_blocks_total;
    uint32_t gpu_blocks_used;
    uint32_t gpu_blocks_pinned;
    uint32_t host_blocks_total;
    uint32_t host_blocks_used;
    uint32_t host_blocks_pinned;
    uint32_t shared_blocks;
    uint32_t cached_unreferenced;
    uint32_t migrating_blocks;
    uint32_t _pad;
    uint64_t gpu_bytes_total;
    uint64_t host_bytes_total;
    uint64_t logical_kv_bytes;
    uint64_t physical_kv_bytes_used;
    uint64_t prefix_hits;
    uint64_t prefix_misses;
    uint64_t cow_copies;
    uint64_t cow_bytes;
    uint64_t mig_h2d_count;
    uint64_t mig_d2h_count;
    uint64_t mig_bytes;
    uint64_t evictions;
    uint64_t reclaims;
} zwaan_paged_kv_stats_t;

/* ---------- Default Initializers ---------- */

ZWAAN_API zwaan_engine_params_t      zwaan_engine_default_params(void);
ZWAAN_API zwaan_model_params_t       zwaan_model_default_params(void);
ZWAAN_API zwaan_context_params_t     zwaan_context_default_params(void);
ZWAAN_API zwaan_paged_kv_params_t    zwaan_paged_kv_default_params(void);
ZWAAN_API zwaan_sampling_params_t    zwaan_sampling_default_params(void);
ZWAAN_API zwaan_sampling_ex_params_t zwaan_sampling_ex_default_params(void);

/* ---------- Diagnostics & Error Handling ---------- */

ZWAAN_API uint32_t     zwaan_engine_abi_version(void);
ZWAAN_API const char * zwaan_status_name(zwaan_status_t status);
ZWAAN_API const char * zwaan_last_error_message(void);
ZWAAN_API void         zwaan_clear_last_error(void);

/* ---------- Engine Lifecycle & Discovery ---------- */

ZWAAN_API zwaan_status_t zwaan_engine_create(
    const zwaan_engine_params_t * params,
    zwaan_engine_t **             out_engine);

ZWAAN_API void zwaan_engine_free(zwaan_engine_t * engine);

ZWAAN_API zwaan_status_t zwaan_engine_get_capabilities(
    const zwaan_engine_t *        engine,
    zwaan_engine_capabilities_t * out_caps);

ZWAAN_API zwaan_status_t zwaan_engine_discover_devices(
    const zwaan_engine_t * engine,
    zwaan_device_info_t *  out_devices,
    size_t                 max_devices,
    size_t *               out_count);

/* ---------- Model Lifecycle & Metadata ---------- */

ZWAAN_API zwaan_status_t zwaan_model_load(
    zwaan_engine_t *             engine,
    const char *                 model_path,
    const zwaan_model_params_t * params,
    zwaan_model_t **             out_model);

ZWAAN_API void zwaan_model_free(zwaan_model_t * model);

ZWAAN_API zwaan_status_t zwaan_model_get_info(
    const zwaan_model_t * model,
    zwaan_model_info_t *  out_info);

/* ---------- Context Lifecycle, Cancellation & KV Control ---------- */

ZWAAN_API zwaan_status_t zwaan_context_create(
    zwaan_model_t *                model,
    const zwaan_context_params_t * params,
    zwaan_context_t **             out_ctx);

ZWAAN_API void zwaan_context_free(zwaan_context_t * ctx);

ZWAAN_API bool zwaan_context_is_invalid(const zwaan_context_t * ctx);

ZWAAN_API zwaan_status_t zwaan_context_reset(zwaan_context_t * ctx);

/* Lock-free atomic cancel trigger (safe from any thread while eval_* runs). */
ZWAAN_API void zwaan_context_cancel(zwaan_context_t * ctx);
ZWAAN_API void zwaan_context_reset_cancel(zwaan_context_t * ctx);

/* Synchronous callback registration/clearing with teardown barrier. */
ZWAAN_API zwaan_status_t zwaan_context_set_abort_callback(
    zwaan_context_t *       ctx,
    zwaan_abort_callback_fn callback,
    void *                  user_data);

/* Remove KV/recurrent state for seq_id in [pos_min, pos_max) (-1 = unbounded). */
ZWAAN_API zwaan_status_t zwaan_kv_rollback(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    seq_id,
    zwaan_pos_t       pos_min,
    zwaan_pos_t       pos_max);

ZWAAN_API zwaan_status_t zwaan_kv_seq_pos_max(
    const zwaan_context_t * ctx,
    zwaan_seq_id_t          seq_id,
    zwaan_pos_t *           out_pos);

/* Multi-sequence lifecycle & per-sequence sampler state (Z1.0 / Z1.1). */
ZWAAN_API zwaan_status_t zwaan_seq_create(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    requested_seq_id, /* -1 => lowest free seq_id */
    zwaan_seq_id_t *  out_seq_id);

ZWAAN_API zwaan_status_t zwaan_seq_destroy(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    seq_id);

ZWAAN_API zwaan_status_t zwaan_seq_reset(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    seq_id);

ZWAAN_API zwaan_status_t zwaan_seq_set_seed(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    seq_id,
    uint32_t          seed);

/* ---------- Coarse-Grained Execution & Logits ---------- */

ZWAAN_API zwaan_status_t zwaan_eval_prefill(
    zwaan_context_t *     ctx,
    zwaan_seq_id_t        seq_id,
    const zwaan_token_t * tokens,
    size_t                n_tokens,
    zwaan_pos_t           pos_start,
    bool                  compute_last_logits);

ZWAAN_API zwaan_status_t zwaan_eval_decode(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    seq_id,
    zwaan_token_t     token,
    zwaan_pos_t       pos,
    bool              compute_logits);

ZWAAN_API zwaan_status_t zwaan_eval_batch(
    zwaan_context_t *          ctx,
    const zwaan_batch_view_t * batch);

/* Borrowed zero-copy host view of output logits (output_index = -1 => last output). */
ZWAAN_API zwaan_status_t zwaan_context_get_logits_view(
    const zwaan_context_t * ctx,
    int32_t                 output_index,
    zwaan_logits_view_t *   out_view);

/* Backend-independent sampling directly from borrowed logits. */
ZWAAN_API zwaan_status_t zwaan_sample_next(
    zwaan_context_t *               ctx,
    int32_t                         output_index,
    const zwaan_sampling_params_t * params,
    const zwaan_token_t *           recent_tokens,
    size_t                          n_recent_tokens,
    zwaan_token_t *                 out_token);

ZWAAN_API zwaan_status_t zwaan_sample_next_ex(
    zwaan_context_t *                  ctx,
    int32_t                            output_index,
    const zwaan_sampling_ex_params_t * params,
    const zwaan_token_t *              recent_tokens,
    size_t                             n_recent_tokens,
    zwaan_token_t *                    out_token);

ZWAAN_API zwaan_status_t zwaan_context_get_telemetry(
    const zwaan_context_t * ctx,
    zwaan_telemetry_t *     out_telemetry);

/* Opt-in Z2 heterogeneous paged KV APIs (additive ABI v1). */
ZWAAN_API zwaan_status_t zwaan_context_create_paged(
    zwaan_model_t *                 model,
    const zwaan_context_params_t *  params,
    const zwaan_paged_kv_params_t * paged_params,
    zwaan_context_t **              out_ctx);

/* Explicit sequence-to-sequence prefix fork (prefix_len == -1 forks full src length).
 * Does not enable automatic cross-request prefix caching. */
ZWAAN_API zwaan_status_t zwaan_seq_fork_prefix(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    src_seq_id,
    zwaan_seq_id_t    dst_seq_id,
    int32_t           prefix_len,
    int32_t *         out_reused_tokens);

ZWAAN_API zwaan_status_t zwaan_kv_get_paged_stats(
    const zwaan_context_t *  ctx,
    zwaan_paged_kv_stats_t * out_stats);

/* Synchronous sequence tier migration (target_tier: 0 = host, 1 = gpu).
 * Waits for transfer completion before returning and invalidates borrowed logits. */
ZWAAN_API zwaan_status_t zwaan_kv_migrate_seq(
    zwaan_context_t * ctx,
    zwaan_seq_id_t    seq_id,
    uint32_t          target_tier);

/* Read-only execution and resource telemetry (additive ABI v1). */
typedef struct zwaan_exec_stats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t graph_builds;
    uint64_t graph_allocs;
    uint64_t graph_reuses;
    uint64_t sync_calls;
    uint64_t last_graph_build_us;
    uint64_t last_graph_alloc_us;
    uint64_t last_compute_us;
    uint64_t last_logits_d2h_us;
    uint64_t compute_workspace_gpu;
    uint64_t compute_workspace_cpu;
    uint64_t kv_cache_bytes;
    int32_t  last_sched_splits;
    uint32_t last_n_outputs;
    bool     using_flash_attn;
    bool     using_gpu_argmax;
    bool     using_pinned_host;
    bool     paged_kv_active;
    uint8_t  _pad[4];
} zwaan_exec_stats_t;

ZWAAN_API zwaan_status_t zwaan_context_get_exec_stats(
    const zwaan_context_t * ctx,
    zwaan_exec_stats_t *    out_stats);

/* ---------- Tokenizer & Chat Template ---------- */

ZWAAN_API zwaan_status_t zwaan_tokenize(
    const zwaan_model_t * model,
    const char *          text,
    size_t                text_len,
    bool                  add_special,
    bool                  parse_special,
    zwaan_token_t *       out_tokens,
    size_t                max_tokens,
    size_t *              out_n_tokens);

ZWAAN_API zwaan_status_t zwaan_token_to_piece(
    const zwaan_model_t * model,
    zwaan_token_t         token,
    bool                  special,
    char *                out_buf,
    size_t                buf_size,
    size_t *              out_len);

ZWAAN_API zwaan_status_t zwaan_detokenize(
    const zwaan_model_t * model,
    const zwaan_token_t * tokens,
    size_t                n_tokens,
    bool                  remove_special,
    bool                  unparse_special,
    char *                out_buf,
    size_t                buf_size,
    size_t *              out_len);

ZWAAN_API bool zwaan_token_is_eog(
    const zwaan_model_t * model,
    zwaan_token_t         token);

ZWAAN_API zwaan_status_t zwaan_apply_chat_template(
    const zwaan_model_t *        model,
    const char *                 tmpl_override,
    const zwaan_chat_message_t * messages,
    size_t                       n_messages,
    bool                         add_assistant,
    char *                       out_buf,
    size_t                       buf_size,
    size_t *                     out_len);

#ifdef __cplusplus
}
#endif

#endif /* ZWAAN_ENGINE_H */
