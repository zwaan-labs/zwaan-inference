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
// - per-head norm when weight->ne[0] == head_dim
// - full-width norm (OLMo2/OLMoE style) when weight->ne[0] == n_head * head_dim
ggml_tensor * build_qk_norm(
    ggml_context * ctx,
    ggml_tensor *  x_3d,
    ggml_tensor *  weight,
    NormKind       kind,
    float          eps,
    int64_t        head_dim,
    int64_t        n_heads,
    int64_t        n_tokens);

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
    int32_t        layer_idx);

// Routed MoE projection helper: dispatches D-04 Zwaan-native Q4_0x8 GGML_OP_CUSTOM when active
// on a host-accessible scale tensor, else standard ggml_mul_mat_id / ggml_mul_mat_id_ext.
inline ggml_tensor * build_moe_proj_id(
        ggml_context *            ctx,
        ggml_tensor *             weight,
        q40::CustomQ40MatMulCtx * native_q40,
        ggml_tensor *             x,
        ggml_tensor *             ids,
        ggml_tensor *             scale_as = nullptr) {
    const bool scale_host_ok = !scale_as || !scale_as->buffer || ggml_backend_buffer_is_host(scale_as->buffer);
    if (native_q40 && scale_host_ok) {
        if (ggml_tensor * y = q40::build_zwaan_q40_custom_mul_mat_id(ctx, x, ids, native_q40, scale_as)) {
            return y;
        }
    }
    return scale_as
        ? ggml_mul_mat_id_ext(ctx, weight, x, ids, scale_as, nullptr)
        : ggml_mul_mat_id(ctx, weight, x, ids);
}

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
    ggml_tensor *        override_down_s    = nullptr);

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
    ggml_tensor *        rope_factors = nullptr);

} // namespace zwaan::native::mla
