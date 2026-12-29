#pragma once
// Zwaan Reusable SSM, Hybrid-Attention, ShortConv, KDA, RWKV, BitNet & Bidirectional Encoder Ops (Z10F).
//
// Zero llama.cpp dependencies (pure libggml compute substrate + Zwaan RecurrentStateStore).
// Matches pinned llama.cpp (1579b02) GGUF metadata keys, tensor layouts, and graph math.
// Every SSM/hybrid/RWKV builder integrates directly with RecurrentStateStore slots so
// sequence isolation, atomic mid-prefill rollback, prefix checkpointing, fork, integrity
// checksums, and memory estimation operate uniformly without per-family state stores.

#include "zwaan_arch_desc.h"
#include "zwaan_recurrent_state.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"

#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native::ssm {

// Per-layer classification inside heterogeneous hybrid stacks (Jamba, Nemotron-H,
// GraniteHybrid, Falcon-H1, LFM2/LFM2-MoE, Kimi-Linear, Mamba/Mamba2).
enum class HybridLayerKind : uint8_t {
    Mamba1       = 0,
    Mamba2       = 1,
    ShortConv    = 2,
    Kda          = 3,
    Attention    = 4,
    MlaAttention = 5,
    FfnOnly      = 6, // Nemotron-H dedicated dense/MoE FFN blocks
    ParallelAttnMamba2 = 7, // Falcon-H1 parallel RoPE attention + Mamba2 branch
};

struct SsmHybridConfig {
    ArchKind kind              = ArchKind::Unsupported;
    int64_t  n_layers          = 0;
    int64_t  n_embd            = 0;
    int64_t  n_vocab           = 0;
    int64_t  n_ff              = 0;
    int64_t  n_head            = 0;
    int64_t  n_head_kv         = 0;
    int64_t  head_dim_k        = 0;
    int64_t  head_dim_v        = 0;
    int64_t  rope_dim          = 0;
    float    rope_freq_base    = 10000.0f;
    float    rope_freq_scale   = 1.0f;
    bool     use_rope          = false;
    RopeMode rope_mode         = RopeMode::None;
    bool     use_qk_norm       = false;
    float    norm_eps          = 1e-5f;
    float    ssm_norm_eps      = 0.0f; // 0 => use norm_eps
    float    embd_scale        = 1.0f;
    float    residual_scale    = 1.0f;
    float    attn_scale        = 0.0f; // 0 => 1/sqrt(head_dim_k)
    float    logit_scale       = 1.0f; // applied as 1/logit_scale when != 1
    // SSM / ShortConv / KDA parameters
    int64_t  ssm_conv_kernel   = 0;
    int64_t  ssm_inner_size    = 0;
    int64_t  ssm_state_size    = 0;
    int64_t  ssm_time_step_rank = 0; // dt_rank (Mamba1) or n_ssm_head (Mamba2)
    int64_t  ssm_group_count   = 1;
    bool     ssm_dt_b_c_rms    = false;
    int64_t  shortconv_l_cache = 0;
    int64_t  kda_head_dim      = 0;
    // MLA parameters (kimi-linear attention layers)
    int64_t  kv_lora_rank      = 0;
    int64_t  q_lora_rank       = 0;
    int64_t  key_length_mla    = 0;
    int64_t  value_length_mla  = 0;
    // MoE / FFN parameters
    bool     use_relu_sqr_ffn  = false;
    int64_t  leading_dense_blocks = 0;
    MoeSpec  moe;
    std::vector<HybridLayerKind> layer_kinds;
    std::vector<int64_t>         n_head_per_layer;
    std::vector<int64_t>         n_head_kv_per_layer;
    std::vector<int64_t>         n_ff_per_layer;
    std::vector<uint8_t>         is_moe_layer;
};

struct SsmLayerWeights {
    ggml_tensor * attn_norm       = nullptr;
    ggml_tensor * ffn_norm        = nullptr;
    // Mamba-1 / Mamba-2
    ggml_tensor * ssm_in          = nullptr;
    ggml_tensor * ssm_conv1d      = nullptr;
    ggml_tensor * ssm_conv1d_b    = nullptr;
    ggml_tensor * ssm_x           = nullptr; // Mamba-1 only
    ggml_tensor * ssm_dt          = nullptr; // Mamba-1 proj [dt_rank, d_inner]
    ggml_tensor * ssm_dt_b        = nullptr;
    ggml_tensor * ssm_dt_norm     = nullptr; // FalconMamba/Jamba
    ggml_tensor * ssm_b_norm      = nullptr;
    ggml_tensor * ssm_c_norm      = nullptr;
    ggml_tensor * ssm_a           = nullptr;
    ggml_tensor * ssm_d           = nullptr;
    ggml_tensor * ssm_norm        = nullptr; // Mamba-2 grouped RMSNorm
    ggml_tensor * ssm_out         = nullptr;
    // LFM2 ShortConv
    ggml_tensor * shortconv_in    = nullptr; // [n_embd, 3*n_embd]
    ggml_tensor * shortconv_conv  = nullptr; // [l_cache, n_embd]
    ggml_tensor * shortconv_out   = nullptr; // [n_embd, n_embd]
    // Kimi-Linear KDA
    ggml_tensor * kda_q_conv      = nullptr;
    ggml_tensor * kda_k_conv      = nullptr;
    ggml_tensor * kda_v_conv      = nullptr;
    ggml_tensor * kda_f_a         = nullptr;
    ggml_tensor * kda_f_b         = nullptr;
    ggml_tensor * kda_beta        = nullptr;
    ggml_tensor * kda_g_a         = nullptr;
    ggml_tensor * kda_g_b         = nullptr;
    ggml_tensor * kda_o_norm      = nullptr;
    // Attention / MLA + FFN / MoE (reuses LayerWeights fields directly)
    LayerWeights  attn_ffn;
    ggml_tensor * ffn_latent_down = nullptr; // Nemotron-H MoE latent
    ggml_tensor * ffn_latent_up   = nullptr;
};

struct SsmModelWeights {
    ggml_tensor *                tok_embd    = nullptr;
    ggml_tensor *                output_norm = nullptr;
    ggml_tensor *                output      = nullptr;
    std::vector<SsmLayerWeights> layers;
};

struct RecurrentMemoryEstimate {
    uint64_t conv_bytes_seq      = 0;
    uint64_t ssm_bytes_seq       = 0;
    uint64_t state_bytes_seq     = 0;
    uint64_t total_state_bytes   = 0;
    uint64_t tx_backup_bytes     = 0;
    uint64_t kv_attn_layers      = 0;
    uint64_t recurrent_layers    = 0;
    uint64_t kv_cache_bytes_f32  = 0;
};

// Build an exact RecurrentStoreConfig + RecurrentStateSchema from any validated SSM/Hybrid/RWKV
// ModelArchDesc so RecurrentStateStore handles allocation, checkpoints, rollback & checksums.
bool build_recurrent_store_config(
    const ModelArchDesc &  desc,
    int32_t                n_seq_max,
    bool                   offload_to_gpu,
    bool                   enable_tx_backups,
    RecurrentStoreConfig & out_cfg,
    std::string *          err_out = nullptr);

RecurrentMemoryEstimate estimate_recurrent_memory_bytes(
    const ModelArchDesc & desc,
    int32_t               n_ctx,
    int32_t               n_seq_max,
    bool                  enable_tx_backups = true);

// Populate SsmHybridConfig strictly from GGUF metadata (no hardcoded model sizes).
ArchValidationResult extract_ssm_hybrid_config(
    const NativeGgufModel & model,
    ArchKind                kind,
    SsmHybridConfig &       out_cfg);

// Reusable transactional SSM / ShortConv / KDA layer builders.
// All require uniform per-sequence batch (n_tokens == n_seq_tokens * n_seqs).
ggml_tensor * build_mamba_layer(
    ggml_context *          ctx,
    ggml_cgraph *           gf,
    ggml_tensor *           cur, // [n_embd, n_tokens]
    const SsmLayerWeights & lw,
    const SsmHybridConfig & cfg,
    ggml_tensor *           conv_states_all, // [conv_cols * d_inner, n_slots] F32
    ggml_tensor *           ssm_states_all,  // [d_state * d_inner, n_slots] F32
    ggml_tensor *           inp_rs_read_i32, // [n_seqs] I32
    ggml_tensor *           inp_rs_write_i64,// [n_seqs] I64
    int32_t                 n_seq_tokens,
    int32_t                 n_seqs,
    int32_t                 layer_idx);

ggml_tensor * build_mamba2_layer(
    ggml_context *          ctx,
    ggml_cgraph *           gf,
    ggml_tensor *           cur, // [n_embd, n_tokens]
    const SsmLayerWeights & lw,
    const SsmHybridConfig & cfg,
    ggml_tensor *           conv_states_all, // [conv_cols * conv_dim, n_slots] F32
    ggml_tensor *           ssm_states_all,  // [d_state * d_inner, n_slots] F32
    ggml_tensor *           inp_rs_read_i32,
    ggml_tensor *           inp_rs_write_i64,
    int32_t                 n_seq_tokens,
    int32_t                 n_seqs,
    int32_t                 layer_idx);

ggml_tensor * build_lfm_shortconv_layer(
    ggml_context *          ctx,
    ggml_cgraph *           gf,
    ggml_tensor *           cur, // [n_embd, n_tokens]
    const SsmLayerWeights & lw,
    const SsmHybridConfig & cfg,
    ggml_tensor *           conv_states_all, // [(l_cache-1) * n_embd, n_slots] F32
    ggml_tensor *           inp_rs_read_i32,
    ggml_tensor *           inp_rs_write_i64,
    int32_t                 n_seq_tokens,
    int32_t                 n_seqs,
    int32_t                 layer_idx);

ggml_tensor * build_kimi_kda_layer(
    ggml_context *          ctx,
    ggml_cgraph *           gf,
    ggml_tensor *           cur, // [n_embd, n_tokens]
    const SsmLayerWeights & lw,
    const SsmHybridConfig & cfg,
    ggml_tensor *           conv_states_all, // [3 * (d_conv-1) * d_inner, n_slots] F32
    ggml_tensor *           ssm_states_all,  // [head_dim^2 * n_head, n_slots] F32
    ggml_tensor *           inp_rs_read_i32,
    ggml_tensor *           inp_rs_write_i64,
    int32_t                 n_seq_tokens,
    int32_t                 n_seqs,
    int32_t                 layer_idx);

struct HybridGraphInputs {
    ggml_tensor * inp_tokens   = nullptr; // I32 [n_tokens]
    ggml_tensor * inp_pos      = nullptr; // I32 [n_tokens]
    ggml_tensor * inp_kv_idxs  = nullptr; // I64 [n_tokens]
    ggml_tensor * inp_mask     = nullptr; // F32 [n_kv, n_tokens, 1, 1]
    ggml_tensor * inp_rs_read  = nullptr; // I32 [n_seqs]
    ggml_tensor * inp_rs_write = nullptr; // I64 [n_seqs]
    ggml_tensor * logits         = nullptr; // F32 [n_vocab, n_tokens]
    ggml_tensor * layer0_inp     = nullptr; // F32 [n_embd, n_tokens]
    ggml_tensor * pre_norm_final = nullptr; // F32 [n_embd, n_tokens]
};

// Complete end-to-end forward graph builder for mamba, mamba2, jamba, falcon-h1,
// nemotron_h, nemotron_h_moe, granitehybrid, lfm2, lfm2moe, and kimi-linear.
// Attention layers read/write `k_caches[il]` / `v_caches[il]` (nullptr for recurrent-only layers).
bool build_hybrid_model_graph(
    ggml_context *                     ctx,
    ggml_cgraph *                      gf,
    const SsmHybridConfig &            cfg,
    const SsmModelWeights &            weights,
    RecurrentStateStore &              state_store,
    const std::vector<ggml_tensor *> & k_caches,
    const std::vector<ggml_tensor *> & v_caches,
    int32_t                            n_seq_tokens,
    int32_t                            n_seqs,
    int32_t                            n_kv,
    HybridGraphInputs &                out_inp);

} // namespace zwaan::native::ssm

namespace zwaan::native::rwkv {

struct RwkvConfig {
    ArchKind kind                 = ArchKind::Unsupported; // Rwkv6, Rwkv6Qwen2, Rwkv7
    int64_t  n_layers             = 0;
    int64_t  n_embd               = 0;
    int64_t  n_ff                 = 0;
    int64_t  n_vocab              = 0;
    int64_t  wkv_head_size        = 0;
    int64_t  time_mix_extra_dim   = 0; // rwkv6
    int64_t  time_decay_extra_dim = 0; // rwkv6
    int64_t  decay_lora_rank      = 0; // rwkv7
    int64_t  iclr_lora_rank       = 0; // rwkv7
    int64_t  v_res_mix_lora_rank  = 0; // rwkv7
    int64_t  gate_lora_rank       = 0; // rwkv7 (0 = ungated)
    int64_t  rescale_every_n      = 0; // rwkv6
    int64_t  token_shift_count    = 2;
    float    norm_eps             = 1e-5f;
};

struct RwkvLayerWeights {
    ggml_tensor * attn_norm    = nullptr;
    ggml_tensor * attn_norm_b  = nullptr;
    ggml_tensor * ffn_norm     = nullptr; // attn_norm_2
    ggml_tensor * ffn_norm_b   = nullptr;
    // Shared time-mix
    ggml_tensor * tm_lerp_x     = nullptr; // rwkv6
    ggml_tensor * tm_lerp_fused = nullptr; // rwkv6 (5) / rwkv7 (5 or 6)
    ggml_tensor * tm_lerp_w     = nullptr;
    ggml_tensor * tm_lerp_k     = nullptr;
    ggml_tensor * tm_lerp_v     = nullptr;
    ggml_tensor * tm_lerp_r     = nullptr;
    ggml_tensor * tm_lerp_g     = nullptr;
    ggml_tensor * tm_w1         = nullptr; // rwkv6 time_mix_w1 / rwkv7 decay w1
    ggml_tensor * tm_w2         = nullptr;
    ggml_tensor * tm_w0         = nullptr; // rwkv7
    ggml_tensor * tm_first      = nullptr; // rwkv6
    ggml_tensor * tm_decay      = nullptr; // rwkv6
    ggml_tensor * tm_decay_w1   = nullptr; // rwkv6
    ggml_tensor * tm_decay_w2   = nullptr; // rwkv6
    ggml_tensor * tm_a0         = nullptr; // rwkv7
    ggml_tensor * tm_a1         = nullptr;
    ggml_tensor * tm_a2         = nullptr;
    ggml_tensor * tm_v0         = nullptr; // rwkv7
    ggml_tensor * tm_v1         = nullptr;
    ggml_tensor * tm_v2         = nullptr;
    ggml_tensor * tm_g1         = nullptr; // rwkv7
    ggml_tensor * tm_g2         = nullptr;
    ggml_tensor * tm_k_k        = nullptr; // rwkv7
    ggml_tensor * tm_k_a        = nullptr; // rwkv7
    ggml_tensor * tm_r_k        = nullptr; // rwkv7
    ggml_tensor * tm_key        = nullptr;
    ggml_tensor * tm_value      = nullptr;
    ggml_tensor * tm_receptance = nullptr;
    ggml_tensor * tm_gate       = nullptr; // rwkv6
    ggml_tensor * tm_ln         = nullptr;
    ggml_tensor * tm_ln_b       = nullptr;
    ggml_tensor * tm_output     = nullptr;
    // Channel-mix
    ggml_tensor * cm_lerp_k     = nullptr;
    ggml_tensor * cm_lerp_r     = nullptr; // rwkv6
    ggml_tensor * cm_key        = nullptr;
    ggml_tensor * cm_value      = nullptr;
    ggml_tensor * cm_receptance = nullptr; // rwkv6
    // Hybrid SwiGLU MLP (rwkv6qwen2 / arwkv7)
    ggml_tensor * ffn_gate      = nullptr;
    ggml_tensor * ffn_up        = nullptr;
    ggml_tensor * ffn_down      = nullptr;
};

struct RwkvModelWeights {
    ggml_tensor *                 tok_embd      = nullptr;
    ggml_tensor *                 tok_norm      = nullptr;
    ggml_tensor *                 tok_norm_b    = nullptr;
    ggml_tensor *                 output_norm   = nullptr;
    ggml_tensor *                 output_norm_b = nullptr;
    ggml_tensor *                 output        = nullptr;
    std::vector<RwkvLayerWeights> layers;
};

struct RwkvGraphInputs {
    ggml_tensor * inp_tokens   = nullptr; // I32 [n_tokens]
    ggml_tensor * inp_rs_read  = nullptr; // I32 [n_seqs]
    ggml_tensor * inp_rs_write = nullptr; // I64 [n_seqs]
    ggml_tensor * logits         = nullptr; // F32 [n_vocab, n_tokens]
    ggml_tensor * layer0_inp     = nullptr; // F32 [n_embd, n_tokens]
    ggml_tensor * pre_norm_final = nullptr; // F32 [n_embd, n_tokens]
};

ArchValidationResult extract_rwkv_config(const NativeGgufModel & model, ArchKind kind, RwkvConfig & out_cfg);

ggml_tensor * build_rwkv6_time_mix(
    ggml_context *           ctx,
    ggml_cgraph *            gf,
    ggml_tensor *            cur,    // [n_embd, n_seq_tokens, n_seqs]
    ggml_tensor *            x_prev, // [n_embd, n_seq_tokens, n_seqs]
    const RwkvLayerWeights & lw,
    const RwkvConfig &       cfg,
    ggml_tensor *            wkv_states_all,
    ggml_tensor *            inp_rs_read_i32,
    ggml_tensor *            inp_rs_write_i64,
    int32_t                  n_seq_tokens,
    int32_t                  n_seqs,
    int32_t                  layer_idx);

ggml_tensor * build_rwkv6_channel_mix(
    ggml_context *           ctx,
    ggml_tensor *            cur,
    ggml_tensor *            x_prev,
    const RwkvLayerWeights & lw);

ggml_tensor * build_rwkv7_time_mix(
    ggml_context *           ctx,
    ggml_cgraph *            gf,
    ggml_tensor *            cur,
    ggml_tensor *            x_prev,
    ggml_tensor *&           first_layer_value,
    const RwkvLayerWeights & lw,
    const RwkvConfig &       cfg,
    ggml_tensor *            wkv_states_all,
    ggml_tensor *            inp_rs_read_i32,
    ggml_tensor *            inp_rs_write_i64,
    int32_t                  n_seq_tokens,
    int32_t                  n_seqs,
    int32_t                  layer_idx);

ggml_tensor * build_rwkv7_channel_mix(
    ggml_context *           ctx,
    ggml_tensor *            cur,
    ggml_tensor *            x_prev,
    const RwkvLayerWeights & lw);

bool build_rwkv_model_graph(
    ggml_context *           ctx,
    ggml_cgraph *            gf,
    const RwkvConfig &       cfg,
    const RwkvModelWeights & weights,
    RecurrentStateStore &    state_store,
    int32_t                  n_seq_tokens,
    int32_t                  n_seqs,
    RwkvGraphInputs &        out_inp);

} // namespace zwaan::native::rwkv

namespace zwaan::native::encoder {

enum class PoolingKind : uint8_t {
    None = 0,
    Mean = 1,
    Cls  = 2,
    Last = 3,
};

struct EncoderConfig {
    ArchKind      kind           = ArchKind::Unsupported; // Bert, NomicBert, JinaBertV2, ModernBert, GritLm
    int64_t       n_layers       = 0;
    int64_t       n_embd         = 0;
    int64_t       n_ff           = 0;
    int64_t       n_head         = 0;
    int64_t       n_head_kv      = 0;
    int64_t       head_dim       = 0;
    int64_t       n_vocab        = 0;
    int64_t       n_ctx_train    = 0;
    int64_t       n_embd_out     = 0;
    bool          causal         = false;
    bool          use_pos_embd   = false;
    bool          use_type_embd  = false;
    bool          use_rope       = false;
    bool          use_alibi      = false;
    float         alibi_max_bias = 8.0f;
    bool          pre_norm       = false; // true: modern-bert / gritlm; false: post-norm bert/nomic/jina
    bool          norm_has_bias  = true;
    NormKind      norm_kind      = NormKind::LayerNorm;
    RopeMode      rope_mode      = RopeMode::Neox;
    float         rope_freq_base = 10000.0f;
    float         rope_freq_base_swa = 10000.0f;
    int64_t       sliding_window = 0;
    FfnActivation ffn_act        = FfnActivation::GeGlu; // SwiGlu / GeGlu / GeGluErf
    bool          ffn_gated      = false;
    PoolingKind   pooling        = PoolingKind::Mean;
    bool          l2_normalize   = true;
    float         norm_eps       = 1e-12f;
    std::vector<uint8_t> is_swa_layer;
};

struct EncoderLayerWeights {
    ggml_tensor * attn_norm       = nullptr;
    ggml_tensor * attn_norm_b     = nullptr;
    ggml_tensor * wqkv            = nullptr;
    ggml_tensor * bqkv            = nullptr;
    ggml_tensor * wq              = nullptr;
    ggml_tensor * bq              = nullptr;
    ggml_tensor * wk              = nullptr;
    ggml_tensor * bk              = nullptr;
    ggml_tensor * wv              = nullptr;
    ggml_tensor * bv              = nullptr;
    ggml_tensor * attn_q_norm     = nullptr;
    ggml_tensor * attn_q_norm_b   = nullptr;
    ggml_tensor * attn_k_norm     = nullptr;
    ggml_tensor * attn_k_norm_b   = nullptr;
    ggml_tensor * wo              = nullptr;
    ggml_tensor * bo              = nullptr;
    ggml_tensor * attn_out_norm   = nullptr;
    ggml_tensor * attn_out_norm_b = nullptr;
    ggml_tensor * ffn_norm        = nullptr;
    ggml_tensor * ffn_norm_b      = nullptr;
    ggml_tensor * ffn_gate        = nullptr;
    ggml_tensor * ffn_up          = nullptr;
    ggml_tensor * ffn_up_b        = nullptr;
    ggml_tensor * ffn_down        = nullptr;
    ggml_tensor * ffn_down_b      = nullptr;
    ggml_tensor * layer_out_norm  = nullptr;
    ggml_tensor * layer_out_norm_b = nullptr;
};

struct EncoderModelWeights {
    ggml_tensor *                    tok_embd    = nullptr;
    ggml_tensor *                    pos_embd    = nullptr;
    ggml_tensor *                    type_embd   = nullptr;
    ggml_tensor *                    tok_norm    = nullptr;
    ggml_tensor *                    tok_norm_b  = nullptr;
    ggml_tensor *                    output_norm = nullptr;
    ggml_tensor *                    dense_2     = nullptr;
    ggml_tensor *                    dense_2_b   = nullptr;
    std::vector<EncoderLayerWeights> layers;
};

struct EncoderGraphInputs {
    ggml_tensor * inp_tokens   = nullptr; // I32 [n_tokens]
    ggml_tensor * inp_pos      = nullptr; // I32 [n_tokens]
    ggml_tensor * inp_mask     = nullptr; // F32 [n_tokens, n_tokens, 1, 1] (global / alibi)
    ggml_tensor * inp_mask_swa = nullptr; // F32 [n_tokens, n_tokens, 1, 1] (optional symmetric SWA)
    ggml_tensor * embeddings   = nullptr; // F32 [n_embd_out, n_tokens]
};

ArchValidationResult extract_encoder_config(const NativeGgufModel & model, ArchKind kind, EncoderConfig & out_cfg);

// Fill non-causal attention mask [n_tokens, n_tokens] with optional ALiBi slope bias and/or
// symmetric sliding window (`|i - j| > window` => -inf).
void fill_bidirectional_mask(
    float * data,
    int32_t n_tokens,
    int32_t n_head,
    bool    causal,
    int32_t swa_window,
    bool    use_alibi,
    float   alibi_max_bias,
    int32_t head_idx_if_per_head = -1);

// Host-side pooling & optional L2 normalization matching sentence-transformers/llama.cpp.
std::vector<float> apply_pooling_and_norm(
    const float * token_embds, // [n_tokens * dim] row-major (token-major)
    int32_t       n_tokens,
    int32_t       dim,
    PoolingKind   pooling,
    bool          l2_normalize);

bool build_bidirectional_encoder_graph(
    ggml_context *              ctx,
    ggml_cgraph *               gf,
    const EncoderConfig &       cfg,
    const EncoderModelWeights & weights,
    int32_t                     n_tokens,
    EncoderGraphInputs &        out_inp);

} // namespace zwaan::native::encoder

namespace zwaan::native::bitnet {

struct BitNetConfig {
    int64_t  n_layers       = 0;
    int64_t  n_embd         = 0;
    int64_t  n_ff           = 0;
    int64_t  n_head         = 0;
    int64_t  n_head_kv      = 0;
    int64_t  head_dim       = 0;
    int64_t  n_vocab        = 0;
    int64_t  rope_dim       = 0;
    int64_t  n_ctx_train    = 2048;
    float    rope_freq_base = 10000.0f;
    float    norm_eps       = 1e-5f;
    bool     use_relu_sqr   = false; // false: llama.cpp-v240 bitnet.cpp SiLU; true: HF BitNet-b1.58-2B4T ReLU^2
    RopeMode rope_mode      = RopeMode::Neox;
};

struct BitNetLayerWeights {
    ggml_tensor * attn_norm     = nullptr;
    ggml_tensor * attn_sub_norm = nullptr;
    ggml_tensor * wq            = nullptr;
    ggml_tensor * wk            = nullptr;
    ggml_tensor * wv            = nullptr;
    ggml_tensor * wo            = nullptr;
    ggml_tensor * wo_b          = nullptr;
    ggml_tensor * ffn_norm      = nullptr;
    ggml_tensor * ffn_sub_norm  = nullptr;
    ggml_tensor * ffn_gate      = nullptr;
    ggml_tensor * ffn_up        = nullptr;
    ggml_tensor * ffn_down      = nullptr;
};

struct BitNetModelWeights {
    ggml_tensor *                   tok_embd    = nullptr;
    ggml_tensor *                   output_norm = nullptr;
    ggml_tensor *                   output      = nullptr; // nullptr => tied to tok_embd
    std::vector<BitNetLayerWeights> layers;
};

struct BitNetGraphInputs {
    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * inp_pos    = nullptr;
    ggml_tensor * inp_mask   = nullptr;
    ggml_tensor * logits     = nullptr;
};

bool ggml_supports_ternary_type(ggml_type type, bool on_gpu);

bool build_bitnet_model_graph(
    ggml_context *             ctx,
    ggml_cgraph *              gf,
    const BitNetConfig &       cfg,
    const BitNetModelWeights & weights,
    int32_t                    n_tokens,
    BitNetGraphInputs &        out_inp);

} // namespace zwaan::native::bitnet
