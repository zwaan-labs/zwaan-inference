// Zwaan Encoder-Decoder (T5) Runner with Immutable Per-Seq Cross-KV Slab (Z10F Wave 2.1, D-ABI-3).
// Matches llama.cpp-v240/src/models/t5.cpp with pure libggml compute and zwaan_rel_pos_ops.
#pragma once

#include "zwaan_encdec.h"
#include "zwaan_gguf_loader.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zwaan::native::ext {

struct T5EncLayer {
    ggml_tensor * attn_norm  = nullptr;
    ggml_tensor * attn_rel_b = nullptr;
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    ggml_tensor * ffn_norm   = nullptr;
    ggml_tensor * ffn_gate   = nullptr;
    ggml_tensor * ffn_up     = nullptr;
    ggml_tensor * ffn_down   = nullptr;
};

struct T5DecLayer {
    ggml_tensor * attn_norm       = nullptr;
    ggml_tensor * attn_rel_b      = nullptr;
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    ggml_tensor * attn_norm_cross = nullptr;
    ggml_tensor * wq_cross = nullptr, * wk_cross = nullptr, * wv_cross = nullptr, * wo_cross = nullptr;
    ggml_tensor * ffn_norm        = nullptr;
    ggml_tensor * ffn_gate        = nullptr;
    ggml_tensor * ffn_up          = nullptr;
    ggml_tensor * ffn_down        = nullptr;
};

class EncDecRunner {
public:
    ~EncDecRunner();

    static zwaan_status_t create(
        const std::string &              model_path,
        const zwaan_encdec_params_t &    params,
        std::unique_ptr<EncDecRunner> &  out,
        std::string &                    err);

    void fill_info(zwaan_encdec_info_t & info) const;

    zwaan_status_t encode(
        zwaan_seq_id_t        seq_id,
        const zwaan_token_t * enc_tokens,
        size_t                n_enc_tokens,
        std::string &         err);

    zwaan_status_t decode(
        zwaan_seq_id_t               seq_id,
        const zwaan_token_t *        dec_tokens,
        size_t                       n_dec_tokens,
        zwaan_pos_t                  pos_start,
        bool                         all_logits,
        zwaan_encdec_logits_view_t & out_view,
        std::string &                err);

    zwaan_status_t rollback_decoder(zwaan_seq_id_t seq_id, zwaan_pos_t new_pos_len, std::string & err);
    zwaan_status_t clear_encoder_state(zwaan_seq_id_t seq_id, std::string & err);

private:
    struct SeqState {
        bool                              has_enc = false;
        int32_t                           n_enc   = 0;
        int32_t                           dec_pos = 0;
        std::vector<std::vector<float>>   k_cross; // [dec_layer][kv_dim * n_enc]
        std::vector<std::vector<float>>   v_cross; // [dec_layer][kv_dim * n_enc]
        std::vector<std::vector<float>>   k_self;  // [dec_layer][kv_dim * n_ctx]
        std::vector<std::vector<float>>   v_self;  // [dec_layer][kv_dim * n_ctx]
    };

    int64_t  n_enc_layers_ = 0;
    int64_t  n_dec_layers_ = 0;
    int64_t  n_embd_       = 0;
    int64_t  n_ff_         = 0;
    int64_t  n_head_       = 0;
    int64_t  n_head_kv_    = 0;
    int64_t  head_dim_     = 0;
    int64_t  n_vocab_      = 0;
    int64_t  n_rel_bkts_   = 32;
    int64_t  n_rel_dist_   = 128;
    int32_t  dec_start_id_ = 0;
    int32_t  n_ctx_        = 256;
    int32_t  n_seq_max_    = 1;
    int32_t  n_threads_    = 2;
    float    norm_eps_     = 1e-6f;
    uint64_t weight_bytes_ = 0;
    uint64_t self_kv_bytes_ = 0;

    ggml_backend_t        backend_    = nullptr;
    ggml_context *        w_ctx_      = nullptr;
    ggml_backend_buffer_t w_buf_      = nullptr;
    ggml_tensor *         tok_embd_   = nullptr;
    ggml_tensor *         out_norm_enc_ = nullptr;
    ggml_tensor *         out_norm_dec_ = nullptr;
    ggml_tensor *         output_     = nullptr;
    std::vector<T5EncLayer> enc_layers_;
    std::vector<T5DecLayer> dec_layers_;

    std::vector<SeqState> seqs_;
    std::vector<float>    last_logits_;
};

} // namespace zwaan::native::ext
