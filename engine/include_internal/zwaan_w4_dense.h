#pragma once
// Zwaan Z10-Final Wave 1.5 Dense / Attention-Variant / GraniteSwitch / MLA-Next Support.
// Zero llama.cpp dependencies (pure libggml compute ops).
//
// Owns:
//   - ArchKind 120..133 (Mistral4, MobileLlm, GptJ, GraniteSwitch, DeepSeek32, DeepSeek4,
//     DeepSeek41, GlmDsa, Glm5Next, BailingMoe3, MiniMaxM3, MistralLarge4, HyV4, HyV4Flash)
//   - Sidecar weights Z10fW4Weights (immutable, owned by NativeWeightModel)
//   - Per-runner state Z10fW4RunnerState (mutable KV/indexer/KDA/router buffers via ZwaanBufferPool)
//   - End-to-end validation, weight registration, graph construction, and host input upload.

#include "zwaan_arch_desc.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace zwaan::native {

struct MaterializeResult;
struct Qwen2LayerWeights;
class NativeWeightModel;

inline bool is_z10f_w4_mla_next_arch(ArchKind kind) {
    return kind == ArchKind::DeepSeek32    || kind == ArchKind::DeepSeek4  ||
           kind == ArchKind::DeepSeek41    || kind == ArchKind::GlmDsa     ||
           kind == ArchKind::Glm5Next      || kind == ArchKind::BailingMoe3||
           kind == ArchKind::MiniMaxM3     || kind == ArchKind::MistralLarge4 ||
           kind == ArchKind::HyV4          || kind == ArchKind::HyV4Flash;
}

inline bool is_z10f_w4_custom_arch(ArchKind kind) {
    return kind == ArchKind::GraniteSwitch || is_z10f_w4_mla_next_arch(kind);
}

inline bool is_z10f_w4_mla_next_name(const std::string & a) {
    return a == "deepseek32"    || a == "deepseek4"  || a == "deepseek41"    ||
           a == "glm-dsa"       || a == "glm5-next"  || a == "bailingmoe3"   ||
           a == "minimax-m3"    || a == "mistral-large4" ||
           a == "hy_v4"         || a == "hy_v4_flash";
}

inline bool is_z10f_w4_custom_name(const std::string & a) {
    return a == "graniteswitch" || is_z10f_w4_mla_next_name(a);
}

const char * w4_dense_arch_kind_name(ArchKind kind);

bool try_map_w4_dense_profile(
    const NativeGgufModel & model,
    ModelArchDesc &         d,
    std::string &           err,
    bool &                  handled);

ArchValidationResult finalize_w4_dense_hparams(
    const NativeGgufModel & model,
    ModelArchDesc &         d);

ArchValidationResult validate_w4_dense_arch(
    const NativeGgufModel & model,
    ModelArchDesc &         out_desc);

// Per-layer sidecar weights for GraniteSwitch + 10 MLA-Next architectures.
struct Z10fW4LayerWeights {
    // Hyper-connection (iHC for hy_v4/hy_v4_flash; mHC Sinkhorn for deepseek4/deepseek41/glm5-next)
    ggml_tensor * hc_attn_fn    = nullptr;
    ggml_tensor * hc_attn_base  = nullptr;
    ggml_tensor * hc_attn_scale = nullptr;
    ggml_tensor * hc_ffn_fn     = nullptr;
    ggml_tensor * hc_ffn_base   = nullptr;
    ggml_tensor * hc_ffn_scale  = nullptr;

    // Attention / MLA-Next / DeepSeek4 / MistralLarge4 / HyV4 tensors
    ggml_tensor * wq_a          = nullptr;
    ggml_tensor * wq_a_norm     = nullptr;
    ggml_tensor * wq_b          = nullptr;
    ggml_tensor * wq            = nullptr;
    ggml_tensor * wk            = nullptr;
    ggml_tensor * wv            = nullptr;
    ggml_tensor * wkv           = nullptr;
    ggml_tensor * wkv_a_mqa     = nullptr;
    ggml_tensor * wkv_a_norm    = nullptr;
    ggml_tensor * wk_b          = nullptr;
    ggml_tensor * wv_b          = nullptr;
    ggml_tensor * wo            = nullptr;
    ggml_tensor * wo_a          = nullptr;
    ggml_tensor * wo_b          = nullptr;
    ggml_tensor * wqkv          = nullptr;
    ggml_tensor * attn_q_norm   = nullptr;
    ggml_tensor * attn_k_norm   = nullptr;
    ggml_tensor * attn_gate     = nullptr;
    ggml_tensor * attn_sinks    = nullptr;
    ggml_tensor * attn_ssmax_w  = nullptr;
    ggml_tensor * attn_ssmax_b  = nullptr;
    ggml_tensor * attn_post_norm = nullptr;
    ggml_tensor * ffn_post_norm  = nullptr;

    // Compressor (deepseek4 / deepseek41)
    ggml_tensor * comp_score    = nullptr;
    ggml_tensor * comp_norm     = nullptr;
    ggml_tensor * comp_rope     = nullptr;

    // DSA / MSA sparse indexer
    ggml_tensor * idx_q_b       = nullptr;
    ggml_tensor * idx_q_proj    = nullptr;
    ggml_tensor * idx_q_norm    = nullptr;
    ggml_tensor * idx_q_norm_b  = nullptr;
    ggml_tensor * idx_k         = nullptr;
    ggml_tensor * idx_k_norm    = nullptr;
    ggml_tensor * idx_k_norm_b  = nullptr;
    ggml_tensor * idx_proj      = nullptr;
    ggml_tensor * idx_ssmax_w   = nullptr;
    ggml_tensor * idx_ssmax_b   = nullptr;
    ggml_tensor * idx_kpool_val = nullptr;
    ggml_tensor * idx_kpool_gate= nullptr;
    ggml_tensor * idx_kpool_ape = nullptr;
    ggml_tensor * idx_comp_norm = nullptr;

    // KDA linear attention (glm5-next / bailingmoe3)
    ggml_tensor * kda_conv_q    = nullptr;
    ggml_tensor * kda_conv_k    = nullptr;
    ggml_tensor * kda_conv_v    = nullptr;
    ggml_tensor * kda_f_a       = nullptr;
    ggml_tensor * kda_f_b       = nullptr;
    ggml_tensor * kda_beta      = nullptr;
    ggml_tensor * kda_a         = nullptr;
    ggml_tensor * kda_dt_bias   = nullptr;
    ggml_tensor * kda_g_a       = nullptr;
    ggml_tensor * kda_g_b       = nullptr;
    ggml_tensor * kda_norm      = nullptr;

    // Engram PLE (deepseek41 / hy_v4_flash)
    ggml_tensor * engram_kv          = nullptr;
    ggml_tensor * engram_kv_b        = nullptr;
    ggml_tensor * engram_gate        = nullptr;
    ggml_tensor * engram_lookup_norm = nullptr;
    ggml_tensor * engram_pre_gamma   = nullptr;
    ggml_tensor * engram_hc_scale    = nullptr;

    // Hash-routed / latent MoE extensions
    ggml_tensor * ffn_gate_tid2eid = nullptr;
    ggml_tensor * ffn_routed_down  = nullptr;
    ggml_tensor * ffn_routed_up    = nullptr;

    // GraniteSwitch stacked 3D LoRA adapters {in, rank, n_slots} / {rank, out, n_slots}
    ggml_tensor * lora_q_a = nullptr; ggml_tensor * lora_q_b = nullptr;
    ggml_tensor * lora_k_a = nullptr; ggml_tensor * lora_k_b = nullptr;
    ggml_tensor * lora_v_a = nullptr; ggml_tensor * lora_v_b = nullptr;
    ggml_tensor * lora_o_a = nullptr; ggml_tensor * lora_o_b = nullptr;
    ggml_tensor * lora_gate_a = nullptr; ggml_tensor * lora_gate_b = nullptr;
    ggml_tensor * lora_up_a   = nullptr; ggml_tensor * lora_up_b   = nullptr;
    ggml_tensor * lora_down_a = nullptr; ggml_tensor * lora_down_b = nullptr;
};

struct Z10fW4Weights {
    // Global sidecar tensors
    ggml_tensor * hc_head_fn    = nullptr;
    ggml_tensor * hc_head_base  = nullptr;
    ggml_tensor * hc_head_scale = nullptr;
    ggml_tensor * rope_freqs    = nullptr;

    // Hyper-connection configuration
    bool          use_ihc           = false;
    bool          use_mhc           = false;
    int64_t       hc_mult           = 0;
    int64_t       hc_sinkhorn_iters = 20;
    float         hc_eps            = 1e-6f;
    float         hc_magnitude      = 2.0f;

    // MLA-Next & indexer configuration
    int64_t       q_lora_rank         = 0;
    int64_t       kv_lora_rank        = 0;
    int64_t       hd_k_mla            = 0;
    int64_t       hd_v_mla            = 0;
    int64_t       o_lora_rank         = 0;
    int64_t       o_group_count       = 0;
    int64_t       idx_n_head          = 0;
    int64_t       idx_head_size       = 0;
    int64_t       idx_top_k           = 0;
    int64_t       idx_kpool           = 0;
    bool          idx_kpool_sel_tail  = false;
    int64_t       idx_block_size      = 0;
    int64_t       idx_local_blocks    = 0;
    int64_t       leading_dense       = 0;
    int64_t       hash_layer_count    = 0;
    int64_t       n_expert_latent     = 0;
    float         swiglu_clamp_exp    = 0.0f;
    float         swiglu_clamp_shexp  = 0.0f;
    float         kda_gate_lower_bound = 0.0f;
    bool          kda_safe_gate       = false;
    bool          attn_gate_per_head  = false;
    float         compress_rope_base  = 10000.0f;

    std::vector<int64_t> compress_ratio;       // per layer: 0, 1, 2, 4, 128
    std::vector<int32_t> kv_source_layer;      // per layer: -1 self or src >= 0
    std::vector<int32_t> idx_source_layer;     // per layer: -1 self or src >= 0
    std::vector<uint8_t> use_rope_layer;       // per layer
    std::vector<uint8_t> is_swa_layer;         // per layer
    std::vector<uint8_t> is_kda_layer;         // per layer
    std::vector<uint8_t> is_indexer_full;      // per layer
    std::vector<uint8_t> is_ple_layer;         // per layer

    // Engram PLE config
    int64_t                ple_ngram_size      = 0;
    int64_t                ple_heads_per_ngram = 0;
    int64_t                ple_n_heads         = 0;
    int64_t                ple_head_dim        = 0;
    int32_t                engram_pad_id       = 0;
    std::vector<uint32_t>  ple_head_vocab_sizes;
    std::vector<uint32_t>  ple_head_offsets;
    std::vector<uint64_t>  ple_layer_multipliers;
    std::vector<int64_t>   engram_token_map;

    // GraniteSwitch config
    int64_t                gs_adapter_count    = 0;
    int64_t                gs_lora_rank        = 0;
    float                  gs_router_gain      = 10000.0f;
    std::vector<int32_t>   gs_activate_ids;
    std::vector<int32_t>   gs_substitute_ids;

    std::vector<Z10fW4LayerWeights> layers;
};

using W4TensorRegistrar = std::function<MaterializeResult(
    const std::string & name, bool on_gpu, ggml_tensor *& slot)>;

MaterializeResult register_w4_dense_weights(
    const NativeGgufModel &          gguf,
    const ModelArchDesc &            arch,
    int64_t                          gpu_layers,
    bool                             offload_output,
    bool                             offload_tok,
    const W4TensorRegistrar &        reg,
    ggml_tensor *&                   tok_embd,
    ggml_tensor *&                   output_norm,
    ggml_tensor *&                   output,
    ggml_tensor *&                   ple_tok_embd,
    std::vector<Qwen2LayerWeights> & base_layers,
    Z10fW4Weights &                  w4,
    bool &                           out_tied);

// Per-runner mutable state for GraniteSwitch and MLA-Next (allocated via ZwaanBufferPool).
struct Z10fW4LayerState {
    ggml_tensor * k_lat       = nullptr; // [k_store_dim, kv_cap] F32 (or GQA K flat)
    ggml_tensor * v_lat       = nullptr; // [v_store_dim, kv_cap] F32 (minimax-m3 only)
    ggml_tensor * comp_score  = nullptr; // [k_store_dim, kv_cap] F32 (dsv4/dsv41 compressor)
    ggml_tensor * idx_k       = nullptr; // [idx_hd, kv_cap] F32 (DSA indexer keys)
    ggml_tensor * conv_q      = nullptr; // [conv_k-1, conv_dim_q, n_seq_max] F32
    ggml_tensor * conv_k      = nullptr; // [conv_k-1, conv_dim_k, n_seq_max] F32
    ggml_tensor * conv_v      = nullptr; // [conv_k-1, conv_dim_v, n_seq_max] F32
    ggml_tensor * ssm_s       = nullptr; // [hd, hd, nh, n_seq_max] F32
};

struct Z10fW4GraphHandles {
    ggml_tensor * inp_tokens       = nullptr;
    ggml_tensor * inp_pos          = nullptr;
    ggml_tensor * inp_kv_idxs      = nullptr;
    ggml_tensor * inp_mask         = nullptr;
    ggml_tensor * inp_mask_swa     = nullptr;
    ggml_tensor * inp_out_id       = nullptr;
    ggml_tensor * inp_router_ksig  = nullptr; // [1, n_tokens] F32
    ggml_tensor * inp_router_vval  = nullptr; // [1, n_tokens] F32
    ggml_tensor * inp_router_q     = nullptr; // [1, n_tokens] F32
    ggml_tensor * inp_ssmax_logpos = nullptr; // [1, n_tokens] F32
    ggml_tensor * inp_rs_read      = nullptr; // [n_seqs] I32
    ggml_tensor * inp_rs_write     = nullptr; // [n_seqs] I64
    std::vector<ggml_tensor *> inp_engram_ids;
    std::vector<ggml_tensor *> inp_engram_valid;
    ggml_tensor * logits           = nullptr;
    int32_t       n_outputs        = 0;
};

struct Z10fW4SeqSlot {
    bool                 active = false;
    int32_t              n_used = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> positions;
    std::vector<int32_t> cells;
};

struct Z10fW4BatchPlan {
    std::vector<int32_t> seq_ids;
    std::vector<int32_t> positions;
    std::vector<int64_t> kv_idxs;
    std::vector<int32_t> prev_n_used;
    std::vector<int32_t> added_cells;
    int32_t              active_kv_pad = 0;
    bool                 is_overwrite  = false;
    std::string          error;
};

class Z10fW4RunnerState {
public:
    bool init(
        const NativeWeightModel & model,
        ZwaanBufferPool &         pool,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            gpu_be,
        ggml_backend_t            cpu_be,
        int32_t                   n_ctx,
        int32_t                   n_seq_max,
        std::string &             err_out);

    void destroy(ZwaanBufferPool & pool);
    void clear_all();
    bool has_kda() const { return has_kda_; }
    bool is_granite_switch() const { return is_granite_switch_; }
    int32_t kv_cap() const { return kv_cap_; }
    int32_t n_seq_max() const { return n_seq_max_; }

    bool create_seq(int32_t req_id, int32_t & out_id, std::string & err);
    bool destroy_seq(int32_t seq_id, std::string & err);
    bool reset_seq(int32_t seq_id, std::string & err);
    bool is_seq_active(int32_t seq_id) const;
    int32_t seq_n_used(int32_t seq_id) const;
    int32_t seq_pos_max(int32_t seq_id) const;
    int32_t total_n_used() const;

    bool prepare_batch(
        const int32_t *   tokens,
        const int32_t *   seq_ids,
        const int32_t *   positions,
        int32_t           n_tokens,
        Z10fW4BatchPlan & out_plan);
    void commit_batch(const Z10fW4BatchPlan & plan, const int32_t * tokens);
    void abort_batch(const Z10fW4BatchPlan & plan);
    bool rollback_seq_range(int32_t seq_id, int32_t pos_min, int32_t pos_max, std::string & err);

    const std::vector<Z10fW4LayerState> & layers() const { return layers_; }
    ggml_tensor * router_k() const { return router_k_; }
    ggml_tensor * router_v() const { return router_v_; }
    ggml_tensor * hadamard_idx() const { return hadamard_idx_; }
    ggml_tensor * hadamard_attn() const { return hadamard_attn_; }
    const std::vector<Z10fW4SeqSlot> & seqs() const { return seqs_; }
    int32_t cell_seq_id(int32_t cell) const {
        return (cell >= 0 && cell < static_cast<int32_t>(cell_seq_.size())) ? cell_seq_[static_cast<size_t>(cell)] : -1;
    }
    int32_t cell_pos(int32_t cell) const {
        return (cell >= 0 && cell < static_cast<int32_t>(cell_pos_.size())) ? cell_pos_[static_cast<size_t>(cell)] : -1;
    }
    int32_t find_prev_token(int32_t seq_id, int32_t pos) const;

    void fill_granite_switch_inputs(
        const Z10fW4Weights &  w4,
        const int32_t *        tokens,
        int32_t                n_tokens,
        std::vector<int32_t> & out_sub_tokens,
        std::vector<float> &   out_ksig,
        std::vector<float> &   out_vval,
        std::vector<float> &   out_q) const;

    void fill_engram_inputs(
        const Z10fW4Weights &       w4,
        int32_t                     engram_idx,
        const int32_t *             tokens,
        const int32_t *             seq_ids,
        const int32_t *             positions,
        int32_t                     n_tokens,
        std::vector<int32_t> &      out_ids,
        std::vector<float> &        out_valid) const;

    void save_kda_checkpoint(int32_t seq_id, int32_t pos_end);
    bool restore_kda_checkpoint(int32_t seq_id, int32_t pos_min, std::string & err);

private:
    struct KdaSnap {
        int32_t pos_end = 0;
        std::vector<std::vector<float>> layer_blobs;
    };

    bool on_gpu_            = false;
    bool has_kda_           = false;
    bool is_granite_switch_ = false;
    int32_t kv_cap_         = 0;
    int32_t n_seq_max_      = 1;
    ggml_context * ctx_     = nullptr;
    std::vector<BufferHandle> handles_;
    std::vector<Z10fW4LayerState> layers_;
    ggml_tensor * router_k_      = nullptr;
    ggml_tensor * router_v_      = nullptr;
    ggml_tensor * hadamard_idx_  = nullptr;
    ggml_tensor * hadamard_attn_ = nullptr;
    std::vector<Z10fW4SeqSlot> seqs_;
    std::vector<int32_t> cell_seq_;
    std::vector<int32_t> cell_pos_;
    std::vector<std::vector<KdaSnap>> kda_snaps_;
};

bool build_w4_dense_graph(
    ggml_context *               ctx,
    ggml_cgraph *                gf,
    const NativeWeightModel &    model,
    const Z10fW4RunnerState &    state,
    int32_t                      n_tokens,
    int32_t                      n_seqs,
    int32_t                      n_kv,
    const std::vector<int32_t> & out_ids,
    Z10fW4GraphHandles &         out_h);

} // namespace zwaan::native
