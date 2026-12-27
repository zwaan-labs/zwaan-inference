// Zwaan Masked Diffusion LLM Runner (Z10F Wave 2.1, D-SUB-4f).
// Supports dream (shifted), llada, llada-moe, rnd1 with zero KV cache and pure libggml compute.
#pragma once

#include "zwaan_arch_desc.h"
#include "zwaan_diffusion.h"
#include "zwaan_gguf_loader.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zwaan::native::ext {

struct DiffLayerWeights {
    ggml_tensor * attn_norm     = nullptr;
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    ggml_tensor * bq = nullptr, * bk = nullptr, * bv = nullptr, * bo = nullptr;
    ggml_tensor * attn_q_norm   = nullptr;
    ggml_tensor * attn_k_norm   = nullptr;
    ggml_tensor * ffn_norm      = nullptr;
    ggml_tensor * ffn_gate      = nullptr;
    ggml_tensor * ffn_up        = nullptr;
    ggml_tensor * ffn_down      = nullptr;
    ggml_tensor * ffn_gate_b    = nullptr;
    ggml_tensor * ffn_up_b      = nullptr;
    ggml_tensor * ffn_down_b    = nullptr;
    ggml_tensor * ffn_gate_inp  = nullptr;
    ggml_tensor * ffn_gate_exps = nullptr;
    ggml_tensor * ffn_up_exps   = nullptr;
    ggml_tensor * ffn_down_exps = nullptr;
};

class DiffusionRunner {
public:
    ~DiffusionRunner();

    static zwaan_status_t create(
        const std::string &                model_path,
        const zwaan_diffusion_params_t &   params,
        std::unique_ptr<DiffusionRunner> & out,
        std::string &                      err);

    void fill_info(zwaan_diffusion_info_t & info) const;

    zwaan_status_t eval_logits(
        const zwaan_token_t * tokens,
        size_t                n_tokens,
        float *               out_logits,
        size_t                out_logits_len,
        std::string &         err);

    zwaan_status_t step(
        const zwaan_diffusion_step_params_t & params,
        zwaan_diffusion_step_result_t &       out_result,
        std::string &                         err);

private:
    zwaan_diffusion_arch_t arch_       = ZWAAN_DIFFUSION_ARCH_UNKNOWN;
    bool     shift_logits_ = false;
    bool     is_moe_       = false;
    int64_t  n_layers_     = 0;
    int64_t  n_embd_       = 0;
    int64_t  n_ff_         = 0;
    int64_t  n_head_       = 0;
    int64_t  n_head_kv_    = 0;
    int64_t  head_dim_     = 0;
    int64_t  n_vocab_      = 0;
    int64_t  n_ctx_train_  = 0;
    int64_t  n_expert_     = 0;
    int64_t  n_exp_used_   = 0;
    int64_t  rope_dim_     = 0;
    RopeMode rope_mode_    = RopeMode::Neox;
    float    rope_base_    = 10000.0f;
    float    norm_eps_     = 1e-5f;
    int32_t  n_threads_    = 2;
    uint64_t weight_bytes_ = 0;

    ggml_backend_t        backend_     = nullptr;
    ggml_context *        w_ctx_       = nullptr;
    ggml_backend_buffer_t w_buf_       = nullptr;
    ggml_tensor *         tok_embd_    = nullptr;
    ggml_tensor *         output_norm_ = nullptr;
    ggml_tensor *         output_      = nullptr;
    ggml_tensor *         output_b_    = nullptr;
    std::vector<DiffLayerWeights> layers_;
    std::vector<float>    step_logits_;
};

} // namespace zwaan::native::ext
