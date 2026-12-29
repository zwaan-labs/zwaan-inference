#pragma once
// Zwaan Reusable Native Architecture Graph Primitives (Z4.1).
//
// Zero llama.cpp dependencies (pure libggml compute ops).
// Composes transformer layers from metadata-driven ModelArchDesc + LayerWeights
// without monolithic per-family runners or copy-pasted inference graphs.

#include "zwaan_arch_desc.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"

#include <cstdint>

namespace zwaan::native::ops {

void set_indexed_name(ggml_tensor * t, const char * base, int32_t il);

// Apply orthogonal Sylvester Walsh-Hadamard transform via GGML FWHT hint.
ggml_tensor * apply_hadamard_rot(ggml_context * ctx, ggml_tensor * x, ggml_tensor * rot);

// RMSNorm or LayerNorm with optional affine weight and bias.
ggml_tensor * build_norm(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  weight,
    ggml_tensor *  bias,
    NormKind       kind,
    float          eps);

// Apply optional Q or K normalization:
// - weightless L2/RMS norm when no_weight == true (Llama 4)
// - per-head 1D [head_dim] or 2D [head_dim, n_heads] norm
// - full-width norm (OLMo2/OLMoE/MPT/MiniMax-M2) when weight->ne[0] == n_head * head_dim
ggml_tensor * build_qk_norm(
    ggml_context * ctx,
    ggml_tensor *  x_3d,
    ggml_tensor *  weight,
    NormKind       kind,
    float          eps,
    int64_t        head_dim,
    int64_t        n_heads,
    int64_t        n_tokens,
    ggml_tensor *  bias = nullptr,
    bool           no_weight = false);

// Fill Llama 4 / Mistral3 / DeepSeek2 attention temperature tuning scale factors:
// log(floor((pos + offset) / floor_scale) + 1.0) * temp_scale + 1.0 (llama-graph.cpp:339-341).
void fill_attn_temp_scale(
    const int32_t * pos,
    int32_t         n_tokens,
    float           temp_scale,
    float           temp_offset,
    int64_t         floor_scale,
    float *         dst);

// Reusable dense/GQA/MQA/MHA attention block (extracted from zwaan_qwen2_graph.cpp).
ggml_tensor * build_dense_layer_attn(
    ggml_context *        ctx,
    ggml_cgraph *         gf,
    ggml_tensor *         cur,
    const LayerWeights &  lw,
    const ModelArchDesc & arch,
    int64_t               il,
    bool                  is_swa,
    int32_t               cur_n_rows,
    int32_t               layer_n_kv,
    ggml_tensor *         cur_pos,
    ggml_tensor *         layer_kv_idxs,
    ggml_tensor *         layer_mask,
    ggml_tensor *         kv_k_dst,
    ggml_tensor *         kv_v_dst,
    ggml_tensor *         kv_k_read,
    ggml_tensor *         kv_v_read,
    ggml_tensor *         k_rot,
    ggml_tensor *         v_rot,
    ggml_tensor *         eff_rope_factors,
    ggml_tensor *         inp_attn_scale,
    bool                  use_flash_attn);

// RoPE supporting Normal, NeoX, IMRoPE (multi-section interleaved), optional frequency factors,
// linear/YaRN/LongRoPE scaling parameters, and None (no-op).
ggml_tensor * build_rope(
    ggml_context *          ctx,
    ggml_tensor *           x_3d,
    ggml_tensor *           inp_pos,
    ggml_tensor *           rope_freqs,
    RopeMode                mode,
    int64_t                 rope_dim,
    int64_t                 n_ctx_train,
    float                   freq_base,
    float                   freq_scale,
    const int32_t *         rope_sections = nullptr,
    const RopeScalingSpec * scaling       = nullptr);

// Softcapping: cap * tanh(x / cap). Returns x unchanged when cap <= 0.
ggml_tensor * build_softcap(ggml_context * ctx, ggml_tensor * x, float cap);

// Gated activation over split (gate, up) tensors.
ggml_tensor * build_gated_activation(
    ggml_context * ctx,
    ggml_tensor *  gate,
    ggml_tensor *  up,
    FfnActivation  act);

// Dense FFN: down(act(gate(x)) * up(x)) with optional biases.
ggml_tensor * build_dense_ffn(
    ggml_context * ctx,
    ggml_tensor *  cur,
    ggml_tensor *  w_gate,
    ggml_tensor *  b_gate,
    ggml_tensor *  w_up,
    ggml_tensor *  b_up,
    ggml_tensor *  w_down,
    ggml_tensor *  b_down,
    FfnActivation  act,
    int32_t        layer_idx,
    const float *  xielu_params = nullptr);

// Routed MoE projection helper: dispatches D-04 Zwaan-native Q4_0x8 GGML_OP_CUSTOM when active
// on a host-accessible scale tensor, else standard ggml_mul_mat_id / ggml_mul_mat_id_ext.
// [Z10F-C2-NATIVE-BEGIN]
inline ggml_tensor * build_moe_proj_id(
        ggml_context *            ctx,
        ggml_tensor *             weight,
        q40::CustomQ40MatMulCtx * native_q40,
        ggml_tensor *             x,
        ggml_tensor *             ids,
        ggml_tensor *             scale_as = nullptr,
        q4k::CustomQ4KMatMulCtx * native_q4k = nullptr) {
    const bool scale_host_ok = !scale_as || !scale_as->buffer || ggml_backend_buffer_is_host(scale_as->buffer);
    if (native_q40 && scale_host_ok) {
        if (ggml_tensor * y = q40::build_zwaan_q40_custom_mul_mat_id(ctx, x, ids, native_q40, scale_as)) {
            return y;
        }
    }
    if (native_q4k && scale_host_ok) {
        if (ggml_tensor * y = q4k::build_zwaan_q4k_custom_mul_mat_id(ctx, x, ids, native_q4k, scale_as)) {
            return y;
        }
    }
    return scale_as
        ? ggml_mul_mat_id_ext(ctx, weight, x, ids, scale_as, nullptr)
        : ggml_mul_mat_id(ctx, weight, x, ids);
}
// [Z10F-C2-NATIVE-END]

// Routed MoE FFN (+ optional shared expert) via ggml_mul_mat_id / ggml_mul_mat_id_ext.
// Supports optional pre-computed router logits (Gemma 4 MoE) and per-layer expert overrides (Z4.3 streaming).
ggml_tensor * build_moe_ffn(
    ggml_context * ctx,
    ggml_cgraph *  gf,
    ggml_tensor *  cur,
    const LayerWeights & lw,
    const MoeSpec &      moe,
    FfnActivation        act,
    int32_t              layer_idx,
    ggml_tensor *        logits_in          = nullptr,
    ggml_tensor *        override_gate_exps = nullptr,
    ggml_tensor *        override_up_exps   = nullptr,
    ggml_tensor *        override_down_exps = nullptr,
    ggml_tensor *        override_gu_exps   = nullptr,
    ggml_tensor *        override_down_s    = nullptr,
    float                router_logit_softcap = 0.0f);

// [Z10F-C2-DENSE-BEGIN]
// GroveMoE adjacent chunk-expert MoE branch (grovemoe.cpp:151-166).
ggml_tensor * build_grovemoe_chexps(
    ggml_context *       ctx,
    ggml_cgraph *        gf,
    ggml_tensor *        cur,
    ggml_tensor *        logits,
    const LayerWeights & lw,
    const MoeSpec &      moe,
    int32_t              layer_idx);
// [Z10F-C2-DENSE-END]

} // namespace zwaan::native::ops

namespace zwaan::native::mla {

// Absorbed DeepSeek V2/V3 Multi-head Latent Attention (matching llama.cpp deepseek2.cpp:495-586).
// Writes compressed latent K ([kv_lora_rank + n_rot, 1, n_tokens]) and V ([kv_lora_rank, 1, n_tokens])
// directly into the 1-head KV cache and applies wk_b / wv_b absorption.
ggml_tensor * build_mla_attention(
    ggml_context *       ctx,
    ggml_cgraph *        gf,
    ggml_tensor *        cur,
    const LayerWeights & lw,
    const ModelArchDesc & arch,
    ggml_tensor *        inp_pos,
    ggml_tensor *        inp_kv_idxs,
    ggml_tensor *        layer_mask,
    ggml_tensor *        kv_k_dst,
    ggml_tensor *        kv_v_dst,
    ggml_tensor *        kv_k_read,
    ggml_tensor *        kv_v_read,
    bool                 use_flash_attn,
    int32_t              n_tokens,
    int32_t              layer_idx,
    ggml_tensor *        rope_factors = nullptr,
    ggml_tensor *        inp_attn_scale = nullptr);

} // namespace zwaan::native::mla
