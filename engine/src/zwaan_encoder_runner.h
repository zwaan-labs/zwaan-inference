// Zwaan Unified Bidirectional Encoder / Embedding / Reranker Runner (Z10F Wave 2.1, D-ABI-1).
// Supports all 13 encoder families with pure libggml compute and zero KV cache:
//   bert, modern-bert, nomic-bert, jina-bert-v2, gritlm, eurobert, neo-bert,
//   llama-embed, gemma-embedding, gemma-embedding2, nomic-bert-moe, jina-bert-v3, t5encoder.
#pragma once

#include "zwaan_arch_desc.h"
#include "zwaan_encode.h"
#include "zwaan_gguf_loader.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native::ext {

struct EncLayerWeights {
    ggml_tensor * attn_norm           = nullptr;
    ggml_tensor * attn_norm_b         = nullptr;
    ggml_tensor * attn_out_norm       = nullptr;
    ggml_tensor * attn_out_norm_b     = nullptr;
    ggml_tensor * attn_post_norm      = nullptr;
    ggml_tensor * wqkv                = nullptr;
    ggml_tensor * bqkv                = nullptr;
    ggml_tensor * wq                  = nullptr;
    ggml_tensor * bq                  = nullptr;
    ggml_tensor * wk                  = nullptr;
    ggml_tensor * bk                  = nullptr;
    ggml_tensor * wv                  = nullptr;
    ggml_tensor * bv                  = nullptr;
    ggml_tensor * wo                  = nullptr;
    ggml_tensor * bo                  = nullptr;
    ggml_tensor * attn_q_norm         = nullptr;
    ggml_tensor * attn_q_norm_b       = nullptr;
    ggml_tensor * attn_k_norm         = nullptr;
    ggml_tensor * attn_k_norm_b       = nullptr;
    ggml_tensor * attn_rel_b          = nullptr;
    ggml_tensor * ffn_norm            = nullptr;
    ggml_tensor * ffn_norm_b          = nullptr;
    ggml_tensor * ffn_post_norm       = nullptr;
    ggml_tensor * ffn_gate            = nullptr;
    ggml_tensor * ffn_up              = nullptr;
    ggml_tensor * ffn_up_b            = nullptr;
    ggml_tensor * ffn_down            = nullptr;
    ggml_tensor * ffn_down_b          = nullptr;
    ggml_tensor * ffn_gate_inp        = nullptr;
    ggml_tensor * ffn_up_exps         = nullptr;
    ggml_tensor * ffn_down_exps       = nullptr;
    ggml_tensor * layer_out_norm      = nullptr;
    ggml_tensor * layer_out_norm_b    = nullptr;
    ggml_tensor * per_layer_inp_gate  = nullptr;
    ggml_tensor * per_layer_proj      = nullptr;
    ggml_tensor * per_layer_post_norm = nullptr;
    ggml_tensor * out_scale           = nullptr;
};

struct EncLoraPair {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
};

class EncoderRunner {
public:
    ~EncoderRunner();

    static zwaan_status_t create(
        const std::string &               model_path,
        const zwaan_encode_params_t &     params,
        std::unique_ptr<EncoderRunner> &  out,
        std::string &                     err);

    void fill_info(zwaan_encode_info_t & info) const;

    zwaan_status_t set_task_lora(const char * adapter_gguf_path, float scale, std::string & err);

    zwaan_status_t run(
        const zwaan_encode_input_t & input,
        zwaan_encode_view_t &        out_view,
        std::string &                err);

private:
    zwaan_encode_arch_t arch_       = ZWAAN_ENCODE_ARCH_UNKNOWN;
    ArchKind            kind_       = ArchKind::Unsupported;
    NormKind            norm_kind_  = NormKind::LayerNorm;
    FfnActivation       ffn_act_    = FfnActivation::GeGlu;
    RopeMode            rope_mode_  = RopeMode::Neox;
    int32_t             default_pool_ = ZWAAN_POOLING_MEAN;
    int64_t             n_layers_   = 0;
    int64_t             n_embd_     = 0;
    int64_t             n_embd_out_ = 0;
    int64_t             n_embd_ple_ = 0;
    int64_t             n_ff_       = 0;
    int64_t             n_head_     = 0;
    int64_t             n_head_kv_  = 0;
    int64_t             head_dim_   = 0;
    int64_t             n_vocab_    = 0;
    int64_t             n_ctx_train_ = 0;
    int64_t             n_ctx_max_  = 0;
    int64_t             swa_window_ = 0;
    int64_t             n_rel_bkts_ = 32;
    int64_t             n_rel_dist_ = 128;
    int64_t             n_expert_   = 0;
    int64_t             n_exp_used_ = 0;
    int64_t             moe_every_  = 0;
    int32_t             n_threads_  = 2;
    bool                pre_norm_   = false;
    bool                norm_bias_  = true;
    bool                use_rope_   = false;
    bool                use_alibi_  = false;
    bool                use_pos_    = false;
    bool                use_rel_b_  = false;
    bool                ffn_gated_  = false;
    bool                scale_embd_ = false;
    bool                is_t5_enc_  = false;
    float               norm_eps_   = 1e-12f;
    float               rope_base_  = 10000.0f;
    float               rope_base_swa_ = 10000.0f;
    float               attn_scale_ = 0.0f;
    float               alibi_max_  = 8.0f;
    uint64_t            weight_bytes_ = 0;
    std::vector<uint8_t> is_swa_;

    ggml_backend_t        backend_    = nullptr;
    ggml_context *        w_ctx_      = nullptr;
    ggml_backend_buffer_t w_buf_      = nullptr;
    ggml_tensor *         tok_embd_   = nullptr;
    ggml_tensor *         pos_embd_   = nullptr;
    ggml_tensor *         type_embd_  = nullptr;
    ggml_tensor *         tok_norm_   = nullptr;
    ggml_tensor *         tok_norm_b_ = nullptr;
    ggml_tensor *         output_norm_ = nullptr;
    ggml_tensor *         output_     = nullptr;
    ggml_tensor *         dense_2_    = nullptr;
    ggml_tensor *         dense_3_    = nullptr;
    ggml_tensor *         ple_proj_   = nullptr;
    ggml_tensor *         ple_norm_   = nullptr;
    ggml_tensor *         cls_        = nullptr;
    ggml_tensor *         cls_b_      = nullptr;
    ggml_tensor *         cls_out_    = nullptr;
    ggml_tensor *         cls_out_b_  = nullptr;
    std::vector<EncLayerWeights> layers_;

    ggml_context *        lora_ctx_   = nullptr;
    ggml_backend_buffer_t lora_buf_   = nullptr;
    float                 lora_scale_ = 0.0f;
    std::unordered_map<std::string, EncLoraPair> lora_;

    std::vector<float>    last_out_;
};

} // namespace zwaan::native::ext
