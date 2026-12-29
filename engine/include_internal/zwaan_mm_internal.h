#pragma once
// Zwaan Native Multimodal Sidecar Internal Types (D-ABI-2, Z10-Final).
// Zero libmtmd / libllama / libgomp / libpython dependencies (pure libggml).

#include "zwaan_arch_desc.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_mm.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace zwaan::mm {

struct MmConfig {
    zwaan::native::ArchKind arch_kind     = zwaan::native::ArchKind::Unsupported;
    zwaan_mm_arch_t         abi_arch      = ZWAAN_MM_ARCH_UNKNOWN;
    zwaan_mm_projector_t    projector     = ZWAAN_MM_PROJ_NONE;
    zwaan_mm_fusion_t       fusion        = ZWAAN_MM_FUSION_SOFT_TOKEN;
    std::string             arch_name;

    // Vision encoder dimensions
    int64_t n_embd_vis           = 0;
    int64_t n_embd_out           = 0;
    int64_t n_ff_vis             = 0;
    int64_t n_head_vis           = 0;
    int64_t head_dim_vis         = 0;
    int64_t n_layers_vis         = 0;
    int64_t patch_size           = 0;
    int64_t temporal_patch_size  = 1;
    int64_t image_size           = 0;
    int64_t spatial_merge        = 1;
    int64_t n_channels           = 3;
    int64_t n_pos_embd_rows      = 0;
    int64_t n_deepstack_layers   = 0;
    int64_t resampler_queries    = 0;
    int64_t window_attn_pattern  = 0;
    float   norm_eps             = 1e-5f;
    float   rope_theta           = 10000.0f;
    bool    use_rms_norm_vis     = false;
    bool    use_gelu_quick       = false;
    bool    use_silu_ffn         = false;
    bool    use_2d_rope          = false;
    bool    use_cls_token        = false;
    bool    drop_cls_after_vit   = false;
    bool    supports_tiling      = false;
    int64_t tile_size            = 0;
    std::array<float, 3> image_mean = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std  = {0.5f, 0.5f, 0.5f};

    // Audio Conformer encoder dimensions (optional)
    bool    has_audio            = false;
    int64_t n_embd_aud           = 0;
    int64_t n_ff_aud             = 0;
    int64_t n_head_aud           = 0;
    int64_t head_dim_aud         = 0;
    int64_t n_layers_aud         = 0;
    int64_t n_mel_bins           = 16;
    int64_t audio_conv_kernel    = 3;

    // Architecture-specific fusion metadata
    int64_t n_cross_kv_layers    = 0;
    int64_t n_cross_head_kv      = 0;
    int64_t cross_head_dim       = 0;
    int64_t vq_codebook_size     = 0;
    int64_t vq_token_offset      = 4;
    int64_t vq_latent_dim        = 0;
    bool    swin_norm            = false;
    int64_t n_altup              = 0;
    int64_t i_altup_act          = 0;
    int64_t laurel_rank          = 0;
    int64_t n_embd_altup         = 0;
    int64_t n_fusion_layers      = 0;
    int64_t fusion_vocab_size    = 0;
    int64_t matformer_ff_dim     = 0;
};

struct MmMemoryEstimate {
    uint64_t weight_bytes            = 0;
    uint64_t vision_activation_bytes = 0;
    uint64_t audio_activation_bytes  = 0;
    uint64_t cross_kv_bytes          = 0;
    uint64_t fusion_scratch_bytes    = 0;
    uint64_t total_bytes             = 0;
};

struct MmVisionLayer {
    ggml_tensor * ln1_w        = nullptr;
    ggml_tensor * ln1_b        = nullptr;
    ggml_tensor * qkv_w        = nullptr;
    ggml_tensor * qkv_b        = nullptr;
    ggml_tensor * q_w          = nullptr;
    ggml_tensor * q_b          = nullptr;
    ggml_tensor * k_w          = nullptr;
    ggml_tensor * k_b          = nullptr;
    ggml_tensor * v_w          = nullptr;
    ggml_tensor * v_b          = nullptr;
    ggml_tensor * o_w          = nullptr;
    ggml_tensor * o_b          = nullptr;
    ggml_tensor * ln2_w        = nullptr;
    ggml_tensor * ln2_b        = nullptr;
    ggml_tensor * ff_gate_w    = nullptr;
    ggml_tensor * ff_gate_b    = nullptr;
    ggml_tensor * ff_up_w      = nullptr;
    ggml_tensor * ff_up_b      = nullptr;
    ggml_tensor * ff_down_w    = nullptr;
    ggml_tensor * ff_down_b    = nullptr;
    // DeepStack (qwen3vl, qwen3vlmoe)
    ggml_tensor * ds_norm_w    = nullptr;
    ggml_tensor * ds_norm_b    = nullptr;
    ggml_tensor * ds_fc1_w     = nullptr;
    ggml_tensor * ds_fc1_b     = nullptr;
    ggml_tensor * ds_fc2_w     = nullptr;
    ggml_tensor * ds_fc2_b     = nullptr;
};

struct MmAudioLayer {
    ggml_tensor * ff1_norm_w   = nullptr;
    ggml_tensor * ff1_norm_b   = nullptr;
    ggml_tensor * ff1_up_w     = nullptr;
    ggml_tensor * ff1_up_b     = nullptr;
    ggml_tensor * ff1_down_w   = nullptr;
    ggml_tensor * ff1_down_b   = nullptr;
    ggml_tensor * attn_norm_w  = nullptr;
    ggml_tensor * attn_norm_b  = nullptr;
    ggml_tensor * q_w          = nullptr;
    ggml_tensor * q_b          = nullptr;
    ggml_tensor * k_w          = nullptr;
    ggml_tensor * k_b          = nullptr;
    ggml_tensor * v_w          = nullptr;
    ggml_tensor * v_b          = nullptr;
    ggml_tensor * o_w          = nullptr;
    ggml_tensor * o_b          = nullptr;
    ggml_tensor * conv_norm_w  = nullptr;
    ggml_tensor * conv_norm_b  = nullptr;
    ggml_tensor * conv_pw1_w   = nullptr;
    ggml_tensor * conv_pw1_b   = nullptr;
    ggml_tensor * conv_dw_w    = nullptr;
    ggml_tensor * conv_dw_b    = nullptr;
    ggml_tensor * conv_pw2_w   = nullptr;
    ggml_tensor * conv_pw2_b   = nullptr;
    ggml_tensor * ff2_norm_w   = nullptr;
    ggml_tensor * ff2_norm_b   = nullptr;
    ggml_tensor * ff2_up_w     = nullptr;
    ggml_tensor * ff2_up_b     = nullptr;
    ggml_tensor * ff2_down_w   = nullptr;
    ggml_tensor * ff2_down_b   = nullptr;
    ggml_tensor * out_norm_w   = nullptr;
    ggml_tensor * out_norm_b   = nullptr;
};

struct MmGemma3nLayer {
    ggml_tensor * per_layer_inp_gate  = nullptr;
    ggml_tensor * per_layer_proj      = nullptr;
    ggml_tensor * per_layer_post_norm = nullptr;
    ggml_tensor * altup_correct_coef  = nullptr;
    ggml_tensor * altup_correct_scale = nullptr;
    ggml_tensor * altup_predict_coef  = nullptr;
    ggml_tensor * altup_router        = nullptr;
    ggml_tensor * altup_router_norm   = nullptr;
    ggml_tensor * laurel_l            = nullptr;
    ggml_tensor * laurel_r            = nullptr;
    ggml_tensor * laurel_post_norm    = nullptr;
};

struct MmGemma3nWeights {
    ggml_tensor * altup_proj           = nullptr;
    ggml_tensor * altup_unembd_proj    = nullptr;
    ggml_tensor * per_layer_tok_embd   = nullptr;
    ggml_tensor * per_layer_model_proj = nullptr;
    ggml_tensor * per_layer_proj_norm  = nullptr;
    std::vector<MmGemma3nLayer> layers;
};

struct MmLoadedModel {
    MmConfig cfg;
    std::unique_ptr<zwaan::native::NativeGgufModel> gguf;
    ggml_context *          weights_ctx = nullptr;
    ggml_backend_buffer_t   weights_buf = nullptr;
    uint64_t                weight_bytes = 0;

    // Vision backbone weights
    ggml_tensor * patch_embd_w  = nullptr;
    ggml_tensor * patch_embd_b  = nullptr;
    ggml_tensor * cls_embd      = nullptr;
    ggml_tensor * pos_embd      = nullptr;
    ggml_tensor * pre_ln_w      = nullptr;
    ggml_tensor * pre_ln_b      = nullptr;
    ggml_tensor * post_ln_w     = nullptr;
    ggml_tensor * post_ln_b     = nullptr;
    std::vector<MmVisionLayer> vis_layers;

    // Projector weights (shared slots across projector variants)
    ggml_tensor * mm_pre_norm_w = nullptr;
    ggml_tensor * mm_pre_norm_b = nullptr;
    ggml_tensor * mm_post_norm_w = nullptr;
    ggml_tensor * mm_post_norm_b = nullptr;
    ggml_tensor * mm_0_w        = nullptr;
    ggml_tensor * mm_0_b        = nullptr;
    ggml_tensor * mm_1_w        = nullptr;
    ggml_tensor * mm_1_b        = nullptr;
    ggml_tensor * mm_2_w        = nullptr;
    ggml_tensor * mm_2_b        = nullptr;
    ggml_tensor * mm_patch_merger_w = nullptr;
    ggml_tensor * mm_img_break  = nullptr;
    ggml_tensor * mm_img_begin  = nullptr;
    ggml_tensor * mm_img_end    = nullptr;
    ggml_tensor * mm_img_newline = nullptr;
    // MiniCPM-V Resampler
    ggml_tensor * resampler_query   = nullptr;
    ggml_tensor * resampler_kv_proj = nullptr;
    ggml_tensor * resampler_ln_q_w  = nullptr;
    ggml_tensor * resampler_ln_q_b  = nullptr;
    ggml_tensor * resampler_ln_kv_w = nullptr;
    ggml_tensor * resampler_ln_kv_b = nullptr;
    ggml_tensor * resampler_q_w     = nullptr;
    ggml_tensor * resampler_q_b     = nullptr;
    ggml_tensor * resampler_k_w     = nullptr;
    ggml_tensor * resampler_k_b     = nullptr;
    ggml_tensor * resampler_v_w     = nullptr;
    ggml_tensor * resampler_v_b     = nullptr;
    ggml_tensor * resampler_o_w     = nullptr;
    ggml_tensor * resampler_o_b     = nullptr;
    ggml_tensor * resampler_ln_post_w = nullptr;
    ggml_tensor * resampler_ln_post_b = nullptr;
    ggml_tensor * resampler_proj    = nullptr;
    // mllama cross-KV projection
    std::vector<ggml_tensor *> cross_k_proj;
    std::vector<ggml_tensor *> cross_v_proj;
    // Chameleon VQ codebook
    ggml_tensor * vq_codebook = nullptr; // [vq_latent_dim, vq_codebook_size]
    ggml_tensor * vq_enc_proj = nullptr; // [n_embd_vis, vq_latent_dim]
    // Audio Conformer weights
    ggml_tensor * aud_sub_w   = nullptr;
    ggml_tensor * aud_sub_b   = nullptr;
    ggml_tensor * aud_proj_w  = nullptr;
    ggml_tensor * aud_proj_b  = nullptr;
    ggml_tensor * aud_mm_0_w  = nullptr;
    ggml_tensor * aud_mm_0_b  = nullptr;
    ggml_tensor * aud_mm_1_w  = nullptr;
    ggml_tensor * aud_mm_1_b  = nullptr;
    std::vector<MmAudioLayer> aud_layers;
    // Gemma3n AltUp/Laurel/PLE fusion weights
    MmGemma3nWeights gemma3n;
    // Optional standalone fusion head (for sidecar-only verification when no text model bound)
    ggml_tensor * fusion_out_norm = nullptr;
    ggml_tensor * fusion_lm_head  = nullptr;

    ~MmLoadedModel();
    MmLoadedModel() = default;
    MmLoadedModel(const MmLoadedModel &) = delete;
    MmLoadedModel & operator=(const MmLoadedModel &) = delete;
};

struct MmSpanRecord {
    const void * ctx_key        = nullptr;
    int32_t      seq_id         = 0;
    int32_t      pos_start      = 0;
    int32_t      pos_end        = 0; // exclusive
    uint64_t     media_id       = 0;
    bool         has_mrope      = false;
    bool         is_cross_kv    = false;
    bool         is_vq_discrete = false;
};

struct MmCrossKvSlot {
    const void *       ctx_key   = nullptr;
    int32_t            seq_id    = 0;
    int32_t            pos_start = 0;
    int32_t            pos_end   = 0;
    int32_t            n_layers  = 0;
    int32_t            n_tokens  = 0;
    int32_t            n_head_kv = 0;
    int32_t            head_dim  = 0;
    std::vector<float> k;
    std::vector<float> v;
};

struct MmResult {
    zwaan_status_t status = ZWAAN_STATUS_OK;
    std::string    error;
    bool ok() const { return status == ZWAAN_STATUS_OK; }
    explicit operator bool() const { return ok(); }
};

void         mm_set_last_error(const std::string & msg);
void         mm_clear_last_error();
const char * mm_last_error_cstr();
void         mm_set_cpu_threads(ggml_backend_t backend, int32_t n_threads);

const char * mm_arch_kind_name(zwaan::native::ArchKind kind);

uint64_t mm_sat_add(uint64_t a, uint64_t b);
uint64_t mm_sat_mul(uint64_t a, uint64_t b);

MmMemoryEstimate estimate_mm_memory(
    const MmConfig & cfg,
    uint64_t         weight_bytes,
    int64_t          n_patches_x,
    int64_t          n_patches_y,
    int64_t          n_tiles,
    int64_t          n_audio_frames,
    int64_t          text_n_tokens);

MmResult load_mmproj_model(
    const char *                     path,
    const zwaan_mm_params_t &        params,
    std::unique_ptr<MmLoadedModel> & out_model,
    ggml_backend_t                   cpu_backend);

MmResult encode_vision_or_video(
    zwaan_mm_context_t *           mm,
    const zwaan_media_desc_t &     desc,
    zwaan_media_embd_handle &      out);

MmResult encode_audio_conformer(
    zwaan_mm_context_t *           mm,
    const zwaan_media_desc_t &     desc,
    zwaan_media_embd_handle &      out);

std::vector<int32_t> generate_mrope_positions_thw(
    size_t                             n_tokens,
    const zwaan_media_embd_t * const * media_spans,
    const size_t *                     media_offsets,
    size_t                             n_media,
    int32_t                            pos_start);

MmResult eval_mixed_batch_fusion(
    zwaan_context_t *           ctx,
    const zwaan_mixed_batch_t & batch);

size_t rollback_media_spans_impl(
    zwaan_mm_context_t * mm,
    const void *         ctx_key,
    int32_t              seq_id,
    int32_t              n_past);

} // namespace zwaan::mm

struct zwaan_media_embd_handle {
    const zwaan_mm_context_t * owner              = nullptr;
    uint64_t                   media_id           = 0;
    uint64_t                   generation         = 0;
    std::vector<float>         data;              // [n_tokens * (1 + n_deepstack) * n_embd]
    int32_t                    n_tokens           = 0;
    int32_t                    n_embd             = 0;
    int32_t                    n_deepstack_layers = 0;
    int32_t                    grid_t             = 1;
    int32_t                    grid_h             = 1;
    int32_t                    grid_w             = 1;
    std::vector<int32_t>       mrope_pos_thw;     // [n_tokens * 3]
    std::vector<int32_t>       vq_token_ids;      // chameleon discrete VQ IDs
    std::vector<float>         cross_k;           // mllama [n_layers * n_tokens * n_head_kv * head_dim]
    std::vector<float>         cross_v;
    int32_t                    n_cross_layers     = 0;
    int32_t                    n_cross_head_kv    = 0;
    int32_t                    cross_head_dim     = 0;
    bool                       has_cross_kv       = false;
    bool                       is_vq_discrete     = false;
    bool                       is_audio           = false;
};

struct zwaan_mm_context {
    std::unique_ptr<zwaan::mm::MmLoadedModel> model;
    ggml_backend_t                            cpu_backend          = nullptr;
    size_t                                    max_media_vram_bytes = 0;
    int32_t                                   n_threads            = 2;
    uint32_t                                  max_tiles            = 4;
    bool                                      enable_audio         = true;
    std::mutex                                mu;
    std::vector<zwaan::mm::MmSpanRecord>      active_spans;
    std::vector<zwaan::mm::MmCrossKvSlot>     cross_kv_slots;
    std::vector<float>                        last_logits;
    uint64_t                                  next_media_id        = 1;
    uint64_t                                  generation           = 1;

    ~zwaan_mm_context();
};
