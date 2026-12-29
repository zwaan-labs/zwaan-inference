/*
 * Zwaan Native Multimodal Sidecar Public C ABI (v1)
 *
 * Design Contracts:
 * 1. Zero Coupling with Frozen Engine ABI v1:
 *    `include/zwaan_engine.h` (`ZWAAN_ENGINE_ABI_VERSION = 1u`, 47/47 symbols)
 *    stays completely untouched. This standalone sidecar header defines
 *    additive multimodal lifecycle, encoding, and mixed-batch fusion entrypoints
 *    using pure libggml compute (zero libmtmd, zero libllama, zero libgomp,
 *    zero libpython).
 *
 * 2. ABI Versioning & Struct Validation:
 *    Every POD struct begins with `uint32_t struct_size` and `uint32_t abi_version`.
 *    Callers MUST initialize structs via `zwaan_mm_default_params()` or set both
 *    fields to `sizeof(T)` and `ZWAAN_MM_ABI_VERSION`. Undersized `struct_size` or
 *    mismatched `abi_version` returns `ZWAAN_STATUS_ABI_MISMATCH`.
 *
 * 3. Memory Admission & Ownership:
 *    `zwaan_mm_params_t.max_media_vram_bytes` enforces fail-closed admission
 *    before weight buffers or patch-activation graphs are allocated; exceeding
 *    the budget returns `ZWAAN_STATUS_ADMISSION_REJECTED`.
 *    Destroy every `zwaan_media_embd_t` before its parent `zwaan_mm_context_t`.
 *    Borrowed pointers in `zwaan_media_embd_view_t` remain valid only until
 *    `zwaan_media_embd_free()`.
 *
 * 4. Exception Firewall:
 *    No C++ exception may cross this C boundary. Diagnostics are stored in a
 *    thread-local buffer accessible via `zwaan_mm_last_error_message()`.
 */

#ifndef ZWAAN_MM_H
#define ZWAAN_MM_H

#include "zwaan_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ZWAAN_EXT_API
#  if defined(_WIN32)
#    if defined(ZWAAN_EXT_BUILD) || defined(ZWAAN_MM_BUILD)
#      define ZWAAN_EXT_API __declspec(dllexport)
#    else
#      define ZWAAN_EXT_API __declspec(dllimport)
#    endif
#  else
#    define ZWAAN_EXT_API __attribute__((visibility("default")))
#  endif
#endif

#define ZWAAN_MM_ABI_VERSION 1u

/* Opaque sidecar handles */
typedef struct zwaan_mm_context        zwaan_mm_context_t;
typedef struct zwaan_media_embd_handle zwaan_media_embd_t;

typedef enum zwaan_media_kind {
    ZWAAN_MEDIA_IMAGE_RGB8    = 1,
    ZWAAN_MEDIA_AUDIO_PCM_F32 = 2,
    ZWAAN_MEDIA_VIDEO_RGB8    = 3
} zwaan_media_kind_t;

typedef enum zwaan_mm_arch {
    ZWAAN_MM_ARCH_UNKNOWN       = 0,
    ZWAAN_MM_ARCH_LLAVA         = 1,
    ZWAAN_MM_ARCH_PIXTRAL       = 2,
    ZWAAN_MM_ARCH_QWEN2VL       = 3,
    ZWAAN_MM_ARCH_QWEN3VL       = 4,
    ZWAAN_MM_ARCH_QWEN3VLMOE    = 5,
    ZWAAN_MM_ARCH_MINICPMV      = 6,
    ZWAAN_MM_ARCH_INTERNVL      = 7,
    ZWAAN_MM_ARCH_MOONDREAM     = 8,
    ZWAAN_MM_ARCH_CLIP_MMPROJ   = 9,
    ZWAAN_MM_ARCH_COGVLM        = 10,
    ZWAAN_MM_ARCH_HUNYUAN_VL    = 11,
    ZWAAN_MM_ARCH_DEEPSEEK2_OCR = 12,
    ZWAAN_MM_ARCH_PADDLEOCR     = 13,
    ZWAAN_MM_ARCH_GEMMA3N       = 14,
    ZWAAN_MM_ARCH_MLLAMA        = 15,
    ZWAAN_MM_ARCH_CHAMELEON     = 16
} zwaan_mm_arch_t;

typedef enum zwaan_mm_projector {
    ZWAAN_MM_PROJ_NONE              = 0,
    ZWAAN_MM_PROJ_MLP               = 1,
    ZWAAN_MM_PROJ_MLP_NORM          = 2,
    ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP = 3,
    ZWAAN_MM_PROJ_PIXEL_SHUFFLE_MLP = 4,
    ZWAAN_MM_PROJ_RESAMPLER         = 5,
    ZWAAN_MM_PROJ_CONV2D_PERCEIVER  = 6,
    ZWAAN_MM_PROJ_AVG_POOL_PROJ     = 7,
    ZWAAN_MM_PROJ_CROSS_KV_PROJ     = 8,
    ZWAAN_MM_PROJ_VQ_CODEBOOK       = 9
} zwaan_mm_projector_t;

typedef enum zwaan_mm_fusion {
    ZWAAN_MM_FUSION_SOFT_TOKEN         = 0,
    ZWAAN_MM_FUSION_MROPE_3D           = 1,
    ZWAAN_MM_FUSION_MROPE_3D_DEEPSTACK = 2,
    ZWAAN_MM_FUSION_CROSS_KV           = 3,
    ZWAAN_MM_FUSION_VQ_DISCRETE        = 4,
    ZWAAN_MM_FUSION_GEMMA3N_ALTUP_PLE  = 5
} zwaan_mm_fusion_t;

enum zwaan_mixed_batch_flags {
    ZWAAN_MIXED_BATCH_FLAG_NONE           = 0u,
    ZWAAN_MIXED_BATCH_FLAG_MROPE_3D       = (1u << 0),
    ZWAAN_MIXED_BATCH_FLAG_CROSS_KV       = (1u << 1),
    ZWAAN_MIXED_BATCH_FLAG_VQ_DISCRETE    = (1u << 2),
    ZWAAN_MIXED_BATCH_FLAG_GEMMA3N_PLE    = (1u << 3),
    ZWAAN_MIXED_BATCH_FLAG_COMPUTE_LOGITS = (1u << 4)
};

/* ---------- Versioned POD Structs ---------- */

typedef struct zwaan_mm_params {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  n_gpu_layers;          /* 0 = CPU only */
    int32_t  n_threads;             /* <= 0 defaults to 2 */
    size_t   max_media_vram_bytes;  /* fail-closed admission cap (0 = unlimited) */
    uint32_t max_tiles;             /* dynamic tiling cap (0 = default 4) */
    bool     enable_audio;          /* allow Conformer audio encoding when present */
    uint8_t  _pad[3];
} zwaan_mm_params_t;

typedef struct zwaan_mm_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t arch;                  /* zwaan_mm_arch_t */
    uint32_t projector;             /* zwaan_mm_projector_t */
    uint32_t fusion;                /* zwaan_mm_fusion_t */
    int32_t  n_embd_vision;
    int32_t  n_embd_out;
    int32_t  n_embd_audio;
    int32_t  patch_size;
    int32_t  temporal_patch_size;
    int32_t  spatial_merge;
    int32_t  n_layers_vision;
    int32_t  n_layers_audio;
    int32_t  n_deepstack_layers;
    int32_t  n_cross_kv_layers;
    int32_t  vq_codebook_size;
    bool     has_audio;
    bool     supports_tiling;
    uint8_t  _pad[6];
    uint64_t weight_bytes;
    char     arch_name[32];
} zwaan_mm_info_t;

typedef struct zwaan_media_desc {
    uint32_t     struct_size;
    uint32_t     abi_version;
    uint32_t     kind;              /* zwaan_media_kind_t */
    uint32_t     n_channels;        /* 3 for RGB8 image/video, 1 for mono PCM */
    uint32_t     width;             /* image/video width, or sample_count for audio */
    uint32_t     height;            /* image/video height, or 1 for audio */
    uint32_t     depth;             /* video frame count (0 or 1 for single image/audio) */
    uint32_t     sample_rate;       /* PCM sample rate in Hz (0 defaults to 16000) */
    const void * data;
    size_t       data_bytes;
} zwaan_media_desc_t;

typedef struct zwaan_media_embd_view {
    uint32_t        struct_size;
    uint32_t        abi_version;
    const float *   data;           /* [n_tokens * (1 + n_deepstack_layers) * n_embd] */
    int32_t         n_tokens;
    int32_t         n_embd;
    int32_t         n_deepstack_layers;
    int32_t         grid_t;
    int32_t         grid_h;
    int32_t         grid_w;
    const int32_t * mrope_pos_thw;  /* [n_tokens * 3] interleaved (t,h,w), or NULL */
    const int32_t * vq_token_ids;   /* [n_vq_tokens] discrete VQ IDs, or NULL */
    int32_t         n_vq_tokens;
    bool            has_cross_kv;
    bool            is_vq_discrete;
    bool            is_audio;
    uint8_t         _pad;
    uint64_t        cross_kv_bytes;
    uint64_t        generation;
} zwaan_media_embd_view_t;

typedef struct zwaan_mixed_batch {
    uint32_t                          struct_size;
    uint32_t                          abi_version;
    const zwaan_token_t *             tokens;
    const zwaan_pos_t *               positions;      /* 1x stride, or 3x (t,h,w) if MROPE_3D flag */
    const zwaan_seq_id_t *            seq_ids;        /* NULL => all seq_id */
    const zwaan_media_embd_t * const *media_spans;
    const size_t *                    media_offsets;  /* token index before/at placeholder per span */
    size_t                            n_tokens;
    size_t                            n_media;
    uint32_t                          flags;          /* zwaan_mixed_batch_flags bitmask */
    zwaan_seq_id_t                    seq_id;
    zwaan_pos_t                       pos_start;
    uint32_t                          _pad;
    zwaan_mm_context_t *              mm_ctx;         /* sidecar context (required for fusion/tracking) */
    float *                           out_logits;     /* optional caller buffer [out_logits_len] */
    size_t                            out_logits_len;
} zwaan_mixed_batch_t;

/* ---------- Public Sidecar C99 ABI Entrypoints ---------- */

ZWAAN_EXT_API uint32_t zwaan_mm_abi_version(void);

ZWAAN_EXT_API zwaan_mm_params_t zwaan_mm_default_params(void);

ZWAAN_EXT_API const char * zwaan_mm_last_error_message(void);

ZWAAN_EXT_API zwaan_status_t zwaan_mm_load(
    zwaan_engine_t *          eng,
    const char *              mmproj_path,
    const zwaan_mm_params_t * mp,
    zwaan_mm_context_t **     out_mm);

ZWAAN_EXT_API void zwaan_mm_free(zwaan_mm_context_t * mm);

ZWAAN_EXT_API zwaan_status_t zwaan_mm_get_info(
    const zwaan_mm_context_t * mm,
    zwaan_mm_info_t *          out_info);

ZWAAN_EXT_API zwaan_status_t zwaan_mm_encode_media(
    zwaan_mm_context_t *       mm,
    const zwaan_media_desc_t * desc,
    zwaan_media_embd_t **      out_embd);

ZWAAN_EXT_API void zwaan_media_embd_free(zwaan_media_embd_t * embd);

ZWAAN_EXT_API zwaan_status_t zwaan_media_embd_get_view(
    const zwaan_media_embd_t * embd,
    zwaan_media_embd_view_t *  out_view);

ZWAAN_EXT_API zwaan_status_t zwaan_eval_mixed_batch(
    zwaan_context_t *           ctx,
    const zwaan_mixed_batch_t * batch);

ZWAAN_EXT_API zwaan_status_t zwaan_mm_rollback_media_spans(
    zwaan_mm_context_t * mm,
    zwaan_context_t *    ctx,
    zwaan_seq_id_t       seq_id,
    zwaan_pos_t          n_past,
    size_t *             out_invalidated);

#ifdef __cplusplus
}
#endif

#endif /* ZWAAN_MM_H */
