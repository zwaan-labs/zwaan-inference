#pragma once
// Zwaan Native Speculative Draft Sidecar Runner (EAGLE-3 & Gemma-4 Assistant) — D-SUB-4(e).
// Zero llama.cpp dependencies (pure libggml + NativeGgufModel).

#include "zwaan_buffer_pool.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_spec.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zwaan::native::spec {

enum class SpecStatus : int32_t {
    Ok                = 0,
    InvalidArgument   = 1,
    Unsupported       = 2,
    AdmissionRejected = 3,
    OutOfMemory       = 4,
    InternalError     = 5,
};

struct SpecConfig {
    int32_t n_ctx                = 512;
    int32_t n_seq_max            = 1;
    int32_t n_threads            = 2;
    size_t  max_draft_vram_bytes = 0;
};

struct SpecLayerWeights {
    ggml_tensor * attn_norm      = nullptr;
    ggml_tensor * attn_norm_2    = nullptr;
    ggml_tensor * attn_q_norm    = nullptr;
    ggml_tensor * attn_post_norm = nullptr;
    ggml_tensor * wq             = nullptr;
    ggml_tensor * wk             = nullptr;
    ggml_tensor * wv             = nullptr;
    ggml_tensor * wo             = nullptr;
    ggml_tensor * rope_freqs     = nullptr;
    ggml_tensor * ffn_norm       = nullptr;
    ggml_tensor * ffn_gate       = nullptr;
    ggml_tensor * ffn_up         = nullptr;
    ggml_tensor * ffn_down       = nullptr;
    ggml_tensor * ffn_post_norm  = nullptr;
    ggml_tensor * out_scale      = nullptr;
};

struct SharedKvLayerView {
    const float * k          = nullptr; // [n_kv_total, n_head_kv * head_dim] row-major
    const float * v          = nullptr; // [n_kv_total, n_head_kv * head_dim] row-major
    int32_t       n_kv_total = 0;
    int32_t       n_head_kv  = 0;
    int32_t       head_dim   = 0;
};

using SharedKvProviderFn = bool (*)(void * user, int32_t layer_idx, SharedKvLayerView & out);

struct SharedKvProvider {
    SharedKvProviderFn fn   = nullptr;
    void *             user = nullptr;
};

struct SpecModelInfo {
    zwaan_spec_arch_t arch                 = ZWAAN_SPEC_ARCH_UNKNOWN;
    std::string       arch_name;
    int32_t           n_embd               = 0;
    int32_t           n_embd_target        = 0;
    int32_t           n_vocab              = 0;
    int32_t           n_draft_vocab        = 0;
    int32_t           n_layers             = 0;
    int32_t           n_head               = 0;
    int32_t           n_head_kv            = 0;
    int32_t           head_dim             = 0;
    int32_t           head_dim_swa         = 0;
    int32_t           n_ff                 = 0;
    int32_t           n_extract_layers     = 0;
    int32_t           extract_layers[3]    = {0, 0, 0};
    std::string       extract_layers_source;
    int32_t           sliding_window       = 0;
    int32_t           rope_dim             = 0;
    int32_t           rope_n_ctx_orig      = 0;
    float             rms_eps              = 1e-5f;
    float             rope_freq_base       = 10000.0f;
    float             rope_freq_base_swa   = 10000.0f;
    float             rope_freq_scale      = 1.0f;
    float             rope_ext_factor      = 0.0f;
    float             rope_attn_factor     = 1.0f;
    float             rope_beta_fast       = 32.0f;
    float             rope_beta_slow       = 1.0f;
    bool              norm_before_residual = false;
    bool              norm_before_fc       = false;
    bool              has_own_tok_embd     = false;
    bool              has_own_output       = false;
    bool              has_d2t              = false;
    uint64_t          weight_bytes         = 0;
    uint64_t          kv_bytes             = 0;
    std::vector<uint8_t> is_swa_layer;
    std::vector<int32_t> layer_head_dims;
    std::vector<uint8_t> layer_has_own_kv;
};

class SpecDraftRunner {
public:
    SpecDraftRunner() = default;
    ~SpecDraftRunner();

    SpecDraftRunner(const SpecDraftRunner &) = delete;
    SpecDraftRunner & operator=(const SpecDraftRunner &) = delete;

    static SpecStatus load(
        const std::string &                 gguf_path,
        const SpecConfig &                  cfg,
        const ggml_tensor *                 target_tok_embd,
        const ggml_tensor *                 target_output,
        std::unique_ptr<SpecDraftRunner> &  out,
        std::string &                       err_out);

    const SpecModelInfo & info() const { return info_; }
    const SpecConfig & config() const { return cfg_; }

    SpecStatus encode_features(
        int32_t       seq_id,
        const float * target_hidden,
        size_t        n_tokens,
        size_t        n_embd_in,
        float *       out_g_embd,
        size_t        out_g_len,
        std::string & err_out);

    SpecStatus draft_step(
        int32_t                  seq_id,
        const int32_t *          tokens,
        const int32_t *          positions,
        size_t                   n_tokens,
        const float *            g_embd,
        size_t                   g_embd_len,
        float *                  out_logits,
        size_t                   out_logits_len,
        float *                  out_h_next,
        size_t                   out_h_next_len,
        std::string &            err_out,
        const SharedKvProvider * shared_kv = nullptr);

    SpecStatus rollback_seq(int32_t seq_id, int32_t n_past, int32_t * out_pos_max, std::string & err_out);
    SpecStatus reset_seq(int32_t seq_id, std::string & err_out);
    int32_t    seq_pos_max(int32_t seq_id) const;
    bool       using_gpu() const { return use_gpu_; }
    BufferPoolStats pool_stats() const { return pool_.stats(); }

private:
    struct SeqKv {
        int32_t n_used = 0;
        // Per-layer contiguous F32 K/V slabs: [layer][pos * n_head_kv * head_dim + h * head_dim + d].
        std::vector<std::vector<float>> k;
        std::vector<std::vector<float>> v;
    };

    bool fetch_tensor(const char * name, bool required, ggml_tensor * & out, std::string & err_out);
    SpecStatus run_eagle3_step(
        SeqKv &         skv,
        const int32_t * tokens,
        const int32_t * positions,
        size_t          n_tokens,
        const float *   g_embd,
        float *         out_logits,
        size_t          out_logits_len,
        float *         out_h_next,
        size_t          out_h_next_len,
        std::string &   err_out);
    SpecStatus run_gemma4_step(
        SeqKv &                  skv,
        const int32_t *          tokens,
        const int32_t *          positions,
        size_t                   n_tokens,
        const float *            inp_h,
        float *                  out_logits,
        size_t                   out_logits_len,
        float *                  out_h_next,
        size_t                   out_h_next_len,
        std::string &            err_out,
        const SharedKvProvider * shared_kv);
    void free_resources();

    SpecConfig                       cfg_{};
    SpecModelInfo                    info_{};
    std::unique_ptr<NativeGgufModel> gguf_;
    ggml_backend_dev_t               cpu_dev_ = nullptr;
    ggml_backend_t                   cpu_be_  = nullptr;
    ggml_backend_dev_t               exec_dev_ = nullptr;
    ggml_backend_t                   exec_be_  = nullptr;
    ggml_backend_t                   ext_out_be_ = nullptr;
    bool                             owns_exec_be_ = false;
    bool                             use_gpu_      = false;
    ggml_context *                   wctx_    = nullptr;
    ggml_backend_buffer_t            wbuf_    = nullptr;
    ZwaanBufferPool                  pool_{0};

    ggml_tensor * tok_embd_        = nullptr;
    ggml_tensor * output_          = nullptr;
    ggml_tensor * output_norm_     = nullptr;
    ggml_tensor * enc_output_norm_ = nullptr;
    ggml_tensor * fc_              = nullptr;
    ggml_tensor * d2t_             = nullptr;
    ggml_tensor * top_rope_freqs_  = nullptr;
    ggml_tensor * nextn_proj_pre_  = nullptr;
    ggml_tensor * nextn_proj_post_ = nullptr;
    const ggml_tensor * ext_tok_embd_ = nullptr;
    const ggml_tensor * ext_output_   = nullptr;
    std::vector<int64_t> d2t_host_;
    std::vector<SpecLayerWeights> layers_;
    std::vector<SeqKv> seqs_;
};

namespace detail {
bool check_finite(const float * p, size_t n);
bool tensor_on_host(const ggml_tensor * t);
bool tensor_matches_backend(const ggml_tensor * t, ggml_backend_t be);
bool select_draft_backend(
    uint64_t             weight_bytes,
    uint64_t             kv_bytes,
    uint64_t             scratch_bytes,
    size_t               max_draft_vram_bytes,
    int32_t              n_threads,
    ggml_backend_dev_t   cpu_dev,
    ggml_backend_t       cpu_be,
    ggml_backend_dev_t & out_dev,
    ggml_backend_t &     out_be,
    bool &               out_on_gpu,
    bool &               out_owns_be);
bool project_external_output(
    const ggml_tensor * out_w,
    const float *       rn_host,
    int32_t             n_embd,
    size_t              n_tokens,
    float *             out_logits,
    ggml_backend_t      cpu_be,
    ggml_backend_t      ext_out_be,
    ZwaanBufferPool *   pool,
    std::string &       err_out);
ggml_tensor * rms_norm_op(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps);
bool read_tok_embd_rows(
    const ggml_tensor *  embd_t,
    const int32_t *      tokens,
    size_t               n_tokens,
    int32_t              n_embd,
    std::vector<float> & out,
    std::string &        err_out);
bool compute_and_extract(
    ggml_backend_t                                                    be,
    ggml_context *                                                    ctx,
    ggml_tensor *                                                     root,
    const std::vector<std::pair<ggml_tensor *, std::vector<float>>> & inputs,
    const std::vector<std::pair<ggml_tensor *, float *>> &            outputs,
    std::string &                                                     err_out,
    ZwaanBufferPool *                                                 pool = nullptr);
bool build_causal_mask_f32(
    size_t               n_tokens,
    const int32_t *      positions,
    int32_t              n_kv_total,
    int32_t              swa_window,
    std::vector<float> & mask_out);
} // namespace detail

} // namespace zwaan::native::spec
