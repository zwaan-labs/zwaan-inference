#pragma once
// Zwaan Reusable Hybrid Attention / Gated DeltaNet / HyperConn / PLE-Conv Ops (Z4.2).
//
// Zero llama.cpp dependencies (pure libggml compute substrate).
// Composes qwen35, qwen35moe, qwen3next, and qwen4exp layers from ModelArchDesc + LayerWeights
// matching pinned llama.cpp (1579b02) exactly.

#include "zwaan_arch_desc.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"

#include <cstdint>
#include <vector>

namespace zwaan::native::hybrid {

struct HcMixResult {
    ggml_tensor * mixed  = nullptr; // [n_embd, n_tokens]
    ggml_tensor * inject = nullptr; // [hc, n_tokens] (nullptr for head mixer)
};

// Exact GDN L2 normalization matching 1579b02/src/models/models.h:14-18.
ggml_tensor * build_gdn_l2_norm(ggml_context * ctx, ggml_tensor * x, float eps);

// Gated DeltaNet linear attention layer with persistent conv & SSM state read/writeback.
// Requires uniform per-sequence token count (ubatch n_tokens == n_seq_tokens * n_seqs).
ggml_tensor * build_gated_delta_net_layer(
    ggml_context *       ctx,
    ggml_cgraph *        gf,
    ggml_tensor *        cur,
    const LayerWeights & lw,
    const ModelArchDesc & arch,
    ggml_tensor *        conv_states_all, // [conv_cols * conv_channels, n_slots] F32
    ggml_tensor *        ssm_states_all,  // [head_v^2 * num_v_heads, n_slots] F32
    ggml_tensor *        inp_rs_read_i32, // [n_seqs] I32 for ggml_get_rows
    ggml_tensor *        inp_rs_write_i64,// [n_seqs] I64 for ggml_set_rows
    int32_t              n_seq_tokens,
    int32_t              n_seqs,
    int32_t              layer_idx);

// Qwen hybrid gated full attention (joint [Q, gate] projection, per-head Q/K RMSNorm,
// partial NeoX/IMRoPE, optional KV rotation, FA/STD causal attention, sigmoid gate, wo).
// Note: writes K/V into `k_cache`/`v_cache` via ggml_set_rows(inp_kv_idxs) and reads `k_read`/`v_read`.
ggml_tensor * build_qwen_gated_attention(
    ggml_context *       ctx,
    ggml_cgraph *        gf,
    ggml_tensor *        cur,
    const LayerWeights & lw,
    const ModelArchDesc & arch,
    ggml_tensor *        inp_pos,
    ggml_tensor *        inp_kv_idxs,
    ggml_tensor *        inp_mask,
    ggml_tensor *        k_cache,
    ggml_tensor *        v_cache,
    ggml_tensor *        k_read,
    ggml_tensor *        v_read,
    ggml_tensor *        k_rot,
    ggml_tensor *        v_rot,
    bool                 use_flash_attn,
    int32_t              n_tokens,
    int32_t              layer_idx,
    ggml_tensor *        qsa_sel_mask = nullptr);

// Qwen4 Hyper-Connection stream mixer & residual combiner (1579b02 qwen4exp.cpp:366-464).
HcMixResult build_hc_mix(
    ggml_context * ctx,
    ggml_tensor *  x,             // [n_embd, hc, n_tokens]
    ggml_tensor *  w_norm,        // [hc * n_embd] (reshaped internally to [n_embd, hc])
    ggml_tensor *  w_down,
    ggml_tensor *  w_up,
    ggml_tensor *  w_inject,
    ggml_tensor *  w_down_inject,
    int64_t        n_embd,
    int64_t        hc,
    float          eps,
    int32_t        layer_idx);

ggml_tensor * build_hc_combine(
    ggml_context * ctx,
    ggml_tensor *  residual, // [n_embd, hc, n_tokens]
    ggml_tensor *  block_out,// [n_embd, n_tokens]
    ggml_tensor *  inject,   // [hc, n_tokens]
    int64_t        n_embd,
    int64_t        hc,
    int32_t        layer_idx);

// Exact Qwen4 PLE n-gram hash table row index computation (1579b02 qwen4exp.cpp:1420-1466).
// `prev_tokens` holds `n_tokens * (ngram_size - 1)` predecessor token IDs (oldest-first, -1 if missing).
void compute_qwen4_ple_rows(
    const PleNgramSpec & spec,
    const int32_t *      tokens,
    const int32_t *      prev_tokens,
    int32_t              n_tokens,
    std::vector<int32_t> & out_rows);

// Qwen4 PLE dilated depthwise causal conv with persistent conv state history (1579b02 qwen4exp.cpp:1537-1621).
ggml_tensor * build_ple_ngram_conv(
    ggml_context *       ctx,
    ggml_cgraph *        gf,
    ggml_tensor *        ple_emb,         // [ple_head_dim * ple_n_heads, n_tokens]
    ggml_tensor *        hidden_hc,       // [n_embd, hc, n_tokens]
    const LayerWeights & lw,
    const ModelArchDesc & arch,
    ggml_tensor *        ple_states_all,  // [hist_cols * hc_dim, n_slots] F32
    ggml_tensor *        inp_rs_read_i32,
    ggml_tensor *        inp_rs_write_i64,
    int32_t              n_seq_tokens,
    int32_t              n_seqs,
    int32_t              layer_idx);

} // namespace zwaan::native::hybrid
