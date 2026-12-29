// Zwaan Z10-Final Hybrid/SSM/RWKV Runner Dispatch & Weight-Binding Helpers.
// Wires 11 verified families (mamba, mamba2, jamba, falcon-h1, nemotron_h,
// nemotron_h_moe, granitehybrid, lfm2, lfm2moe, rwkv6, rwkv7) into the single
// shared NativeWeightModel / Qwen2Runner / frozen 47-symbol C99 ABI.
#pragma once

#include "zwaan_arch_desc.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_recurrent_state.h"
#include "zwaan_ssm_ops.h"
#include "zwaan_state_compat.h"

#include "ggml.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace zwaan::native {

struct MaterializeResult;
struct Qwen2LayerWeights;
class NativeWeightModel;

inline bool is_z10f_wired_hybrid_arch(ArchKind kind) {
    return kind == ArchKind::Mamba        || kind == ArchKind::Mamba2       ||
           kind == ArchKind::Jamba        || kind == ArchKind::FalconH1     ||
           kind == ArchKind::NemotronH    || kind == ArchKind::NemotronHMoe ||
           kind == ArchKind::GraniteHybrid|| kind == ArchKind::Lfm2         ||
           kind == ArchKind::Lfm2Moe      || kind == ArchKind::Rwkv6        ||
           kind == ArchKind::Rwkv6Qwen2   || kind == ArchKind::Rwkv7        ||
           kind == ArchKind::Arwkv7       || kind == ArchKind::Plamo2       ||
           kind == ArchKind::BitNet       || kind == ArchKind::Inkling2     ||
           kind == ArchKind::Inkling2Loop || kind == ArchKind::Lfm3         ||
           kind == ArchKind::KimiLinear   || kind == ArchKind::KimiK3       ||
           kind == ArchKind::KimiK31      || kind == ArchKind::MiniMax01    ||
           kind == ArchKind::MiniMaxM1;
}

inline bool is_z10f_wired_hybrid_name(const std::string & a) {
    return a == "mamba"         || a == "mamba2"        || a == "jamba"         ||
           a == "falcon-h1"     || a == "nemotron_h"    || a == "nemotron_h_moe"||
           a == "granitehybrid" || a == "lfm2"          || a == "lfm2moe"       ||
           a == "rwkv6"         || a == "rwkv6qwen2"    || a == "rwkv7"         ||
           a == "arwkv7"        || a == "plamo2"        || a == "bitnet"        || a == "bitnet-b1.58" ||
           a == "inkling2"      || a == "inkling2_loop" || a == "lfm3"          ||
           a == "kimi-linear"   || a == "kimi-k3"       || a == "kimi-k31"      ||
           a == "minimax-01"    || a == "minimax-m1";
}

inline bool is_z10f_pure_recurrent_arch(ArchKind kind) {
    return kind == ArchKind::Mamba || kind == ArchKind::Mamba2 ||
           kind == ArchKind::Rwkv6 || kind == ArchKind::Rwkv6Qwen2 ||
           kind == ArchKind::Rwkv7 || kind == ArchKind::Arwkv7;
}

inline bool is_z10f_rwkv_arch(ArchKind kind) {
    return kind == ArchKind::Rwkv6 || kind == ArchKind::Rwkv6Qwen2 ||
           kind == ArchKind::Rwkv7 || kind == ArchKind::Arwkv7;
}

struct Z10fHybridExtraLayerWeights {
    // SSM / ShortConv tensors beyond Qwen2LayerWeights
    ggml_tensor * ssm_x              = nullptr;
    ggml_tensor * ssm_dt_proj        = nullptr;
    ggml_tensor * ssm_d              = nullptr;
    ggml_tensor * ssm_conv1d_b       = nullptr;
    ggml_tensor * ssm_dt_norm        = nullptr;
    ggml_tensor * ssm_b_norm         = nullptr;
    ggml_tensor * ssm_c_norm         = nullptr;
    ggml_tensor * shortconv_conv     = nullptr;
    ggml_tensor * shortconv_in_proj  = nullptr;
    ggml_tensor * shortconv_out_proj = nullptr;
    ggml_tensor * attn_gate          = nullptr;
    ggml_tensor * attn_sub_norm      = nullptr;
    ggml_tensor * ffn_sub_norm       = nullptr;
    ggml_tensor * ffn_latent_down    = nullptr;
    ggml_tensor * ffn_latent_up      = nullptr;

    // RWKV-6 / RWKV-7 time-mix & channel-mix tensors
    ggml_tensor * tm_lerp_x          = nullptr;
    ggml_tensor * tm_lerp_fused      = nullptr;
    ggml_tensor * tm_lerp_w          = nullptr;
    ggml_tensor * tm_lerp_k          = nullptr;
    ggml_tensor * tm_lerp_v          = nullptr;
    ggml_tensor * tm_lerp_r          = nullptr;
    ggml_tensor * tm_lerp_g          = nullptr;
    ggml_tensor * tm_w0              = nullptr;
    ggml_tensor * tm_w1              = nullptr;
    ggml_tensor * tm_w2              = nullptr;
    ggml_tensor * tm_a0              = nullptr;
    ggml_tensor * tm_a1              = nullptr;
    ggml_tensor * tm_a2              = nullptr;
    ggml_tensor * tm_v0              = nullptr;
    ggml_tensor * tm_v1              = nullptr;
    ggml_tensor * tm_v2              = nullptr;
    ggml_tensor * tm_g1              = nullptr;
    ggml_tensor * tm_g2              = nullptr;
    ggml_tensor * tm_k_k             = nullptr;
    ggml_tensor * tm_k_a             = nullptr;
    ggml_tensor * tm_r_k             = nullptr;
    ggml_tensor * tm_first           = nullptr;
    ggml_tensor * tm_decay           = nullptr;
    ggml_tensor * tm_decay_w1        = nullptr;
    ggml_tensor * tm_decay_w2        = nullptr;
    ggml_tensor * tm_key             = nullptr;
    ggml_tensor * tm_value           = nullptr;
    ggml_tensor * tm_receptance      = nullptr;
    ggml_tensor * tm_gate            = nullptr;
    ggml_tensor * tm_ln              = nullptr;
    ggml_tensor * tm_ln_b            = nullptr;
    ggml_tensor * tm_output          = nullptr;
    ggml_tensor * cm_lerp_k          = nullptr;
    ggml_tensor * cm_lerp_r          = nullptr;
    ggml_tensor * cm_key             = nullptr;
    ggml_tensor * cm_value           = nullptr;
    ggml_tensor * cm_receptance      = nullptr;
    // Z10F D-SUB-4 extra weights (LFM3, Lightning, Inkling2/Loop, Kimi KDA/K3/K3.1)
    ggml_tensor * rope_freqs         = nullptr;
    ggml_tensor * attn_norm_2        = nullptr;
    ggml_tensor * attn_q_clip        = nullptr;
    ggml_tensor * attn_sink_proj     = nullptr;
    ggml_tensor * attn_rel           = nullptr;
    ggml_tensor * attn_rel_bias      = nullptr;
    ggml_tensor * attn_rel_clip      = nullptr;
    ggml_tensor * attn_k_conv        = nullptr;
    ggml_tensor * attn_v_conv        = nullptr;
    ggml_tensor * attn_post_conv     = nullptr;
    ggml_tensor * ffn_post_conv      = nullptr;
    ggml_tensor * attn_q_inp_norm    = nullptr;
    ggml_tensor * attn_k_inp_norm    = nullptr;
    ggml_tensor * attn_v_inp_norm    = nullptr;
    ggml_tensor * attn_k_conv_proj   = nullptr;
    ggml_tensor * attn_v_conv_proj   = nullptr;
    ggml_tensor * attn_res_query     = nullptr;
    ggml_tensor * ffn_res_query      = nullptr;
    ggml_tensor * attn_res_score     = nullptr;
    ggml_tensor * ffn_res_score      = nullptr;
    ggml_tensor * kda_q_conv         = nullptr;
    ggml_tensor * kda_k_conv         = nullptr;
    ggml_tensor * kda_v_conv         = nullptr;
    ggml_tensor * kda_f_a            = nullptr;
    ggml_tensor * kda_f_b            = nullptr;
    ggml_tensor * kda_beta           = nullptr;
    ggml_tensor * kda_g              = nullptr;
    ggml_tensor * kda_g_a            = nullptr;
    ggml_tensor * kda_g_b            = nullptr;
    ggml_tensor * ffn_routed_norm    = nullptr;
    ggml_tensor * idx_q_b            = nullptr;
    ggml_tensor * idx_k              = nullptr;
    ggml_tensor * idx_k_norm         = nullptr;
    ggml_tensor * idx_k_norm_b       = nullptr;
    ggml_tensor * idx_proj           = nullptr;
};

struct Z10fInklingLoopWeights {
    ggml_tensor * msg_query      = nullptr;
    ggml_tensor * ctrl_down[4]   = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor * ctrl_gain[4]   = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor * ctrl_forget[4] = {nullptr, nullptr, nullptr, nullptr};
};

struct Z10fInklingConfig {
    bool    is_loop          = false;
    int64_t n_phys           = 0;
    int64_t n_slots          = 0;
    int64_t n_rel            = 0;
    int64_t n_rel_extent     = 0;
    int64_t n_swa            = 0;
    int64_t attn_res_block   = 1;
    int64_t n_conv           = 0;
    int64_t n_sconv_ch       = 0;
    int64_t log_scale_floor  = 1;
    float   log_scale_alpha  = 0.0f;
    float   qk_clip          = 1.0f;
    float   rel_clip         = 1.0f;
    float   situ_beta        = 1.0f;
    float   situ_linear_beta = 1.0f;
    int64_t n_vocab_unpadded = 0;
    int64_t n_vocab_padded   = 0;
    int64_t loop_start       = 0;
    int64_t loop_end         = 0;
    int64_t loop_count       = 1;
    int64_t gate_rank        = 0;
};

struct Z10fKimiConfig {
    bool    is_k3            = false;
    bool    is_k31           = false;
    int64_t kda_head_dim     = 0;
    int64_t d_conv           = 0;
    int64_t kv_lora_rank     = 0;
    int64_t q_lora_rank      = 0;
    int64_t k_mla            = 0;
    int64_t v_mla            = 0;
    int64_t rope_dim         = 0;
    int64_t nope_dim         = 0;
    int64_t leading_dense    = 0;
    int64_t attn_res_block   = 0;
    float   kda_gate_lb      = -1e38f;
    float   situ_beta        = 1.0f;
    float   situ_linear_beta = 0.0f;
    int64_t idx_n_head       = 0;
    int64_t idx_head_dim     = 0;
    int64_t idx_top_k        = 0;
    float   idx_norm_eps     = 1e-5f;
    std::vector<uint8_t> is_idx_full;
};

struct Z10fHybridExtraWeights {
    std::vector<Z10fHybridExtraLayerWeights> layers;
    std::vector<Z10fInklingLoopWeights>      loop_layers;
    ssm::SsmHybridConfig                     ssm_cfg{};
    rwkv::RwkvConfig                         rwkv_cfg{};
    Z10fInklingConfig                        inkling_cfg{};
    Z10fKimiConfig                           kimi_cfg{};
    ggml_tensor *                            output_res_query = nullptr;
    ggml_tensor *                            output_res_score = nullptr;
    bool                                     bitnet_relu_sqr = false;
};

using HybridRegisterFn = std::function<MaterializeResult(const std::string &, bool, ggml_tensor *&)>;

MaterializeResult register_z10f_hybrid_weights(
    const NativeGgufModel &          gguf,
    const ModelArchDesc &            arch,
    int64_t                          gpu_layers,
    bool                             offload_output,
    bool                             offload_tok,
    const HybridRegisterFn &         reg,
    ggml_tensor *&                   tok_embd,
    ggml_tensor *&                   tok_norm,
    ggml_tensor *&                   tok_norm_b,
    ggml_tensor *&                   output_norm,
    ggml_tensor *&                   output_norm_b,
    ggml_tensor *&                   output,
    std::vector<Qwen2LayerWeights> & base_layers,
    Z10fHybridExtraWeights &         extra,
    bool &                           tied_output_out);

bool build_z10f_hybrid_store_config(
    const ModelArchDesc &         arch,
    int32_t                       n_seq_max,
    bool                          offload_to_gpu,
    bool                          enable_tx_backups,
    uint64_t                      max_checkpoint_bytes,
    uint32_t                      max_checkpoints,
    const StateCompatDescriptor & compat,
    RecurrentStoreConfig &        out_cfg,
    std::string *                 err_out,
    int32_t                       n_ctx = 0);

struct Z10fDsub4GraphInputs {
    ggml_tensor * inp_la_slopes     = nullptr;
    ggml_tensor * inp_la_q_decay    = nullptr;
    ggml_tensor * inp_la_k_decay    = nullptr;
    ggml_tensor * inp_la_diag_decay = nullptr;
    ggml_tensor * inp_rel_idx_swa   = nullptr;
    ggml_tensor * inp_rel_idx_full  = nullptr;
    int32_t       rel_extent_swa    = 0;
    int32_t       rel_extent_full   = 0;
};

void populate_z10f_dsub4_inputs(
    const Z10fDsub4GraphInputs & dsub4,
    int64_t                      n_head,
    int32_t                      n_tokens,
    int32_t                      n_seq_tokens,
    int32_t                      n_seqs,
    int32_t                      n_kv,
    const int32_t *              q_positions,
    const int32_t *              k_positions);

struct Z10fHybridGraphInputs {
    ggml_tensor * inp_tokens   = nullptr;
    ggml_tensor * inp_pos      = nullptr;
    ggml_tensor * inp_kv_idxs  = nullptr;
    ggml_tensor * inp_mask     = nullptr;
    ggml_tensor * inp_mask_swa = nullptr;
    ggml_tensor * inp_out_id   = nullptr;
    ggml_tensor * inp_rs_read  = nullptr;
    ggml_tensor * inp_rs_write = nullptr;
    ggml_tensor * logits         = nullptr;
    ggml_tensor * layer0_inp     = nullptr;
    ggml_tensor * pre_norm_final = nullptr;
    int32_t       n_outputs      = 0;
    Z10fDsub4GraphInputs dsub4{};
};

bool build_z10f_hybrid_graph(
    ggml_context *                     ctx,
    ggml_cgraph *                      gf,
    const NativeWeightModel &          model,
    RecurrentStateStore &              recr,
    const std::vector<ggml_tensor *> & k_layers,
    const std::vector<ggml_tensor *> & v_layers,
    int32_t                            n_tokens,
    int32_t                            n_seq_tokens,
    int32_t                            n_seqs,
    int32_t                            n_kv,
    const std::vector<int32_t> &       out_ids,
    Z10fHybridGraphInputs &            out);

} // namespace zwaan::native
