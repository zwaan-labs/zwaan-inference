// Zwaan Native Composable Transformer Compute Graph Builder (Z4.1).
// Zero llama.cpp dependencies (pure libggml compute substrate).
//
// Composes Qwen2, Llama (dense/MoE/SWA), Qwen3 (dense/MoE), Qwen2MoE, Gemma2/3 dense,
// OLMo2 dense, and OLMoE strictly from metadata-driven ModelArchDesc + reusable ops.

#include "zwaan_arch_ops.h"
#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace zwaan::native {

void Qwen2Runner::pin_graph_inputs_to_gpu(const GraphHandles & gh) {
    if (!sched_ || !gpu_backend_ || !gh.host_embd) { return; }
    if (gh.inp_embd)     { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_embd,     gpu_backend_); }
    if (gh.inp_pos)      { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_pos,      gpu_backend_); }
    if (gh.inp_kv_idxs)  { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_kv_idxs,  gpu_backend_); }
    if (gh.inp_mask)     { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_mask,     gpu_backend_); }
    if (gh.inp_mask_swa) { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_mask_swa, gpu_backend_); }
    if (gh.inp_out_id)   { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_out_id,   gpu_backend_); }
}

bool Qwen2Runner::build_graph(
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        bool                         use_host_embd,
        bool                         use_gpu_argmax,
        GraphHandles &               out_h) {
    out_h = GraphHandles{};
    const auto & arch = model_->arch();
    const size_t nodes_per_layer = arch.moe.enabled
        ? static_cast<size_t>(160 + arch.moe.n_expert_used * 8)
        : (arch.ple_dim > 0 ? 160u : 128u);
    const size_t graph_nodes_cap = std::max<size_t>(
        4096, static_cast<size_t>(arch.n_layers) * nodes_per_layer + 512);

    ggml_init_params gp{};
    gp.mem_size   = graph_meta_buf_.size();
    gp.mem_buffer = graph_meta_buf_.data();
    gp.no_alloc   = true;
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) { return false; }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes_cap, false);

    // 1. Graph inputs (all position-dependent indices passed as graph inputs so decode graph is invariant).
    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * inp_embd   = nullptr;
    ggml_tensor * inpL       = nullptr;
    if (use_host_embd) {
        inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, arch.n_embd, n_tokens);
        ggml_set_name(inp_embd, "inp_embd");
        ggml_set_input(inp_embd);
        inpL = inp_embd;
    } else {
        inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(inp_tokens, "inp_tokens");
        ggml_set_input(inp_tokens);
    }

    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);

    ggml_tensor * inp_kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_name(inp_kv_idxs, "inp_kv_idxs");
    ggml_set_input(inp_kv_idxs);

    const ggml_type mask_type = use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
    bool has_global_layer = false;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                            arch.is_swa_layer[static_cast<size_t>(il)] != 0;
        if (!is_swa) { has_global_layer = true; break; }
    }

    ggml_tensor * inp_mask = nullptr;
    if (has_global_layer) {
        inp_mask = ggml_new_tensor_4d(ctx, mask_type, n_kv, n_tokens, 1, 1);
        ggml_set_name(inp_mask, "KQ_mask");
        ggml_set_input(inp_mask);
    }

    ggml_tensor * inp_mask_swa = nullptr;
    if (arch.any_swa_layer) {
        inp_mask_swa = ggml_new_tensor_4d(ctx, mask_type, n_kv, n_tokens, 1, 1);
        ggml_set_name(inp_mask_swa, "KQ_mask_swa");
        ggml_set_input(inp_mask_swa);
    }

    const int32_t n_outputs = static_cast<int32_t>(out_ids.size());
    const bool slice_last_layer = (n_outputs > 0 && n_outputs < n_tokens);
    ggml_tensor * inp_out_id = nullptr;
    if (slice_last_layer) {
        inp_out_id = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_outputs);
        ggml_set_name(inp_out_id, "inp_out_ids");
        ggml_set_input(inp_out_id);
    }

    // 2. Token embedding lookup (+ optional embedding scale for Gemma2/Gemma3/Gemma4).
    if (!use_host_embd) {
        inpL = ggml_get_rows(ctx, model_->tok_embd(), inp_tokens);
        if (arch.embd_scale != 1.0f) {
            inpL = ggml_scale(ctx, inpL, arch.embd_scale);
        }
        ggml_set_name(inpL, "inp_embd");
    }

    // 2b. Optional Gemma 4 per-layer embeddings (PLE) lookup + projection.
    // Exact math from llama.cpp gemma4.cpp:198-225, 601-658.
    ggml_tensor * inp_per_layer = nullptr;
    if (arch.ple_dim > 0 && model_->per_layer_tok_embd() &&
        model_->per_layer_model_proj() && model_->per_layer_proj_norm()) {
        inp_per_layer = ggml_get_rows(ctx, model_->per_layer_tok_embd(), inp_tokens);
        ggml_build_forward_expand(gf, inp_per_layer); // keep lazy mmap lookup on CPU

        const float ple_tok_scale = std::sqrt(static_cast<float>(arch.ple_dim)) / std::sqrt(2.0f);
        inp_per_layer = ggml_scale(ctx, inp_per_layer, ple_tok_scale);
        inp_per_layer = ggml_reshape_3d(ctx, inp_per_layer, arch.ple_dim, arch.n_layers, n_tokens);

        ggml_tensor * proj_norm_w = ggml_scale(ctx, model_->per_layer_proj_norm(), 1.0f / std::sqrt(2.0f));
        ggml_build_forward_expand(gf, proj_norm_w);

        ggml_tensor * ple_proj = ggml_mul_mat(ctx, model_->per_layer_model_proj(), inpL);
        ple_proj = ggml_reshape_3d(ctx, ple_proj, arch.ple_dim, arch.n_layers, n_tokens);
        const float proj_eps = arch.norm_eps * static_cast<float>(arch.n_embd);
        ple_proj = ggml_rms_norm(ctx, ple_proj, proj_eps);
        ple_proj = ggml_mul(ctx, ple_proj, proj_norm_w);
        ggml_set_name(ple_proj, "per_layer_proj");

        inp_per_layer = ggml_add(ctx, ple_proj, inp_per_layer);
        ggml_set_name(inp_per_layer, "inp_per_layer");
        inp_per_layer = ggml_permute(ctx, inp_per_layer, 0, 2, 1, 3); // [ple_dim, n_tokens, n_layers]
    }

    // 3. Transformer blocks [0 .. n_layers - 1]
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = model_->layers()[static_cast<size_t>(il)];
        const int32_t layer_idx = static_cast<int32_t>(il);
        const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                            arch.is_swa_layer[static_cast<size_t>(il)] != 0;
        const int64_t hd_k = arch.head_dim_k_at(il);
        const int64_t hd_v = arch.head_dim_v_at(il);
        const int64_t rope_dim = (is_swa && arch.rope_dim_swa > 0) ? arch.rope_dim_swa : arch.rope_dim;
        const float rope_base = is_swa ? arch.rope_freq_base_swa : arch.rope_freq_base;
        const float attn_scale = (arch.attn_scale > 0.0f)
            ? arch.attn_scale
            : (1.0f / std::sqrt(static_cast<float>(hd_k)));
        const float kq_scale = arch.prescale_q ? 1.0f : attn_scale;
        const bool has_kv_l = (lw.wk != nullptr);
        ggml_tensor * layer_mask = is_swa ? inp_mask_swa : inp_mask;
        ggml_tensor * inpSA = inpL;

        // 3a. Attention pre-norm (skipped for PostNorm-only architectures such as OLMo2)
        ggml_tensor * cur = (lw.attn_norm != nullptr)
            ? ops::build_norm(ctx, inpL, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps)
            : inpL;
        if (lw.attn_norm != nullptr) {
            ops::set_indexed_name(cur, "attn_norm", layer_idx);
        }

        // 3b. Q projection (+ K/V projections when layer owns KV cache)
        ggml_tensor * Qcur = ggml_mul_mat(ctx, lw.wq, cur);
        if (lw.bq) { Qcur = ggml_add(ctx, Qcur, lw.bq); }
        ops::set_indexed_name(Qcur, "Qcur_proj", layer_idx);
        Qcur = ggml_reshape_3d(ctx, Qcur, hd_k, arch.n_head, n_tokens);

        ggml_tensor * Kcur = nullptr;
        ggml_tensor * Vcur = nullptr;
        if (has_kv_l) {
            Kcur = ggml_mul_mat(ctx, lw.wk, cur);
            if (lw.bk) { Kcur = ggml_add(ctx, Kcur, lw.bk); }
            ops::set_indexed_name(Kcur, "Kcur_proj", layer_idx);
            // Gemma 4 v_fallback_to_k: when attn_v.weight is absent, V reads raw pre-norm Kcur.
            Vcur = lw.wv ? ggml_mul_mat(ctx, lw.wv, cur) : Kcur;
            if (lw.bv) { Vcur = ggml_add(ctx, Vcur, lw.bv); }
            Kcur = ggml_reshape_3d(ctx, Kcur, hd_k, arch.n_head_kv, n_tokens);
        }

        // 3c. Optional Q/K normalization (Qwen3, Qwen3MoE, Gemma3, Gemma4, OLMo2, OLMoE) + Gemma4 V norm
        if (arch.use_qk_norm) {
            Qcur = ops::build_qk_norm(ctx, Qcur, lw.attn_q_norm, arch.norm_kind, arch.norm_eps,
                                      hd_k, arch.n_head, n_tokens);
            ops::set_indexed_name(Qcur, "Qcur_normed", layer_idx);
            if (has_kv_l) {
                Kcur = ops::build_qk_norm(ctx, Kcur, lw.attn_k_norm, arch.norm_kind, arch.norm_eps,
                                          hd_k, arch.n_head_kv, n_tokens);
                ops::set_indexed_name(Kcur, "Kcur_normed", layer_idx);
            }
        }
        if (has_kv_l && arch.v_unscaled_rms_norm) {
            Vcur = ggml_reshape_3d(ctx, Vcur, hd_v, arch.n_head_kv, n_tokens);
            Vcur = ggml_rms_norm(ctx, Vcur, arch.norm_eps);
            ops::set_indexed_name(Vcur, "Vcur_normed", layer_idx);
        }

        // 3d. RoPE (Normal / NeoX / optional SWA base / optional proportional rope_freqs)
        Qcur = ops::build_rope(ctx, Qcur, inp_pos, lw.rope_freqs, arch.rope_mode,
                               rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
        ops::set_indexed_name(Qcur, "Qcur", layer_idx);
        if (has_kv_l) {
            Kcur = ops::build_rope(ctx, Kcur, inp_pos, lw.rope_freqs, arch.rope_mode,
                                   rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
            ops::set_indexed_name(Kcur, "Kcur", layer_idx);
            ops::set_indexed_name(Vcur, "Vcur", layer_idx);
        }

        // 3d-scale. Gemma2/Gemma3 pre-scale Q so attn_logit_softcap applies cleanly to Q*K^T.
        if (arch.prescale_q) {
            Qcur = ggml_scale(ctx, Qcur, attn_scale);
        }

        // 3d-rot. Native Walsh-Hadamard KV rotation for quantized K/V.
        if (ggml_tensor * k_rot = kv_k_rot()) {
            Qcur = ops::apply_hadamard_rot(ctx, Qcur, k_rot);
            if (has_kv_l) { Kcur = ops::apply_hadamard_rot(ctx, Kcur, k_rot); }
        }
        if (has_kv_l) {
            if (ggml_tensor * v_rot = kv_v_rot()) {
                Vcur = ops::apply_hadamard_rot(ctx, Vcur, v_rot);
            }
        }

        // 3e. Position-invariant KV cache write via ggml_set_rows (skipped on shared-KV layers)
        if (has_kv_l) {
            ggml_tensor * k_flat = ggml_view_2d(ctx, Kcur, hd_k * arch.n_head_kv, n_tokens, Kcur->nb[2], 0);
            ggml_tensor * v_flat = ggml_reshape_2d(ctx, Vcur, hd_v * arch.n_head_kv, n_tokens);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_k_layer(layer_idx), k_flat, inp_kv_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_v_layer(layer_idx), v_flat, inp_kv_idxs));
        }

        // 3f. Causal GQA/MQA/MHA Attention (FlashAttention or Standard) + optional softcap
        ggml_tensor * q4 = ggml_view_4d(
            ctx, Qcur, Qcur->ne[0], Qcur->ne[1], n_tokens, 1,
            Qcur->nb[1], Qcur->nb[2], Qcur->nb[2] * n_tokens, 0);
        ggml_tensor * q_perm = ggml_permute(ctx, q4, 0, 2, 1, 3);
        ggml_tensor * k_perm = ggml_permute(ctx, kv_build_k_read_view(ctx, layer_idx, n_kv), 0, 2, 1, 3);
        ggml_tensor * v_perm = ggml_permute(ctx, kv_build_v_read_view(ctx, layer_idx, n_kv), 0, 2, 1, 3);

        if (use_flash_attn_) {
            cur = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm, layer_mask,
                                      kq_scale, 0.0f, arch.attn_logit_softcap);
            ggml_flash_attn_ext_set_n_kv_max(cur, 0);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            ops::set_indexed_name(cur, "__fattn__", layer_idx);
            if (ggml_tensor * v_rot = kv_v_rot()) {
                cur = ops::apply_hadamard_rot(ctx, cur, v_rot);
            }
            cur = ggml_reshape_2d(ctx, cur, hd_v * arch.n_head, n_tokens);
        } else {
            ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            if (arch.attn_logit_softcap > 0.0f) {
                kq = ggml_scale(ctx, kq, kq_scale);
                kq = ops::build_softcap(ctx, kq, arch.attn_logit_softcap);
                kq = ggml_soft_max_ext(ctx, kq, layer_mask, 1.0f, 0.0f);
            } else {
                kq = ggml_soft_max_ext(ctx, kq, layer_mask, kq_scale, 0.0f);
            }
            ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_perm));
            ggml_tensor * kqv = ggml_mul_mat(ctx, v_t, kq);
            cur = ggml_permute(ctx, kqv, 0, 2, 1, 3);
            cur = ggml_cont_2d(ctx, cur, hd_v * arch.n_head, n_tokens);
        }

        // 3g. Attention output projection + optional bias
        cur = ggml_mul_mat(ctx, lw.wo, cur);
        if (lw.bo) { cur = ggml_add(ctx, cur, lw.bo); }
        ops::set_indexed_name(cur, "attn_out", layer_idx);

        // On last layer, slice to only the requested output token rows BEFORE running the final FFN!
        if (il == arch.n_layers - 1 && slice_last_layer) {
            cur   = ggml_get_rows(ctx, cur, inp_out_id);
            inpSA = ggml_get_rows(ctx, inpSA, inp_out_id);
        }

        // Optional post-attention norm (OLMo2, Gemma2, Gemma3)
        if (lw.attn_post_norm != nullptr) {
            cur = ops::build_norm(ctx, cur, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
            ops::set_indexed_name(cur, "attn_post_norm", layer_idx);
        }

        // 3h. Attention residual
        ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
        ops::set_indexed_name(ffn_inp, "ffn_inp", layer_idx);

        // 3i. FFN pre-norm (skipped for PostNorm-only architectures such as OLMo2)
        cur = (lw.ffn_norm != nullptr)
            ? ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps)
            : ffn_inp;
        if (lw.ffn_norm != nullptr) {
            ops::set_indexed_name(cur, "ffn_norm", layer_idx);
        }

        // 3j. Dense FFN or routed MoE FFN (+ optional shared expert)
        if (lw.ffn_gate_inp != nullptr) {
            cur = ops::build_moe_ffn(ctx, gf, cur, lw, arch.moe, arch.ffn_act, layer_idx);
        } else {
            cur = ops::build_dense_ffn(ctx, cur,
                                       lw.ffn_gate, lw.ffn_gate_b,
                                       lw.ffn_up,   lw.ffn_up_b,
                                       lw.ffn_down, lw.ffn_down_b,
                                       arch.ffn_act, layer_idx);
        }
        ops::set_indexed_name(cur, "ffn_out", layer_idx);

        // Optional post-FFN norm (OLMo2, Gemma2, Gemma3)
        if (lw.ffn_post_norm != nullptr) {
            cur = ops::build_norm(ctx, cur, lw.ffn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
            ops::set_indexed_name(cur, "ffn_post_norm", layer_idx);
        }

        // 3k. FFN residual
        inpL = ggml_add(ctx, cur, ffn_inp);

        // 3l. Optional Gemma 4 per-layer embedding (PLE) residual
        if (inp_per_layer && lw.per_layer_inp_gate && lw.per_layer_proj && lw.per_layer_post_norm) {
            ggml_tensor * pe_in = inpL;
            ggml_tensor * pe = ggml_mul_mat(ctx, lw.per_layer_inp_gate, pe_in);
            pe = ggml_gelu(ctx, pe);
            ggml_tensor * inp_this = ggml_view_2d(
                ctx, inp_per_layer, inp_per_layer->ne[0], inp_per_layer->ne[1],
                inp_per_layer->nb[1], static_cast<size_t>(il) * inp_per_layer->nb[2]);
            if (il == arch.n_layers - 1 && slice_last_layer) {
                inp_this = ggml_get_rows(ctx, inp_this, inp_out_id);
            }
            pe = ggml_mul(ctx, pe, inp_this);
            pe = ggml_mul_mat(ctx, lw.per_layer_proj, pe);
            pe = ops::build_norm(ctx, pe, lw.per_layer_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
            ops::set_indexed_name(pe, "per_layer_embd_out", layer_idx);
            inpL = ggml_add(ctx, pe_in, pe);
        }

        // 3m. Optional per-layer output scalar (Gemma 4)
        if (lw.layer_out_scale) {
            inpL = ggml_mul(ctx, inpL, lw.layer_out_scale);
            ops::set_indexed_name(inpL, "out_scaled", layer_idx);
        }
        ops::set_indexed_name(inpL, "l_out", layer_idx);
    }

    // 4. Final norm + LM Head + optional final logit softcap + optional GPU greedy argmax + finite guard
    ggml_tensor * logits     = nullptr;
    ggml_tensor * argmax     = nullptr;
    ggml_tensor * logits_sum = nullptr;
    if (n_outputs > 0) {
        ggml_tensor * cur = ops::build_norm(ctx, inpL, model_->output_norm(), nullptr, arch.norm_kind, arch.norm_eps);
        ggml_set_name(cur, "result_norm");

        logits = ggml_mul_mat(ctx, model_->output(), cur);
        if (model_->output_b()) {
            logits = ggml_add(ctx, logits, model_->output_b());
        }
        if (arch.final_logit_softcap > 0.0f) {
            logits = ops::build_softcap(ctx, logits, arch.final_logit_softcap);
        }
        ggml_set_name(logits, "result_output");
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        if (use_gpu_argmax && n_outputs == 1) {
            argmax = ggml_argmax(ctx, logits);
            ggml_set_name(argmax, "result_argmax");
            ggml_set_output(argmax);
            ggml_build_forward_expand(gf, argmax);

            logits_sum = ggml_sum_rows(ctx, logits);
            ggml_set_name(logits_sum, "result_logits_sum");
            ggml_set_output(logits_sum);
            ggml_build_forward_expand(gf, logits_sum);
        }
    } else {
        ggml_build_forward_expand(gf, inpL);
    }

    out_h.gctx         = ctx;
    out_h.gf           = gf;
    out_h.inp_tokens   = inp_tokens;
    out_h.inp_embd     = inp_embd;
    out_h.inp_pos      = inp_pos;
    out_h.inp_kv_idxs  = inp_kv_idxs;
    out_h.inp_mask     = inp_mask;
    out_h.inp_mask_swa = inp_mask_swa;
    out_h.inp_out_id   = inp_out_id;
    out_h.logits       = logits;
    out_h.argmax       = argmax;
    out_h.logits_sum   = logits_sum;
    out_h.n_tokens     = n_tokens;
    out_h.n_kv         = n_kv;
    out_h.n_outputs    = n_outputs;
    out_h.host_embd    = use_host_embd;
    out_h.gpu_argmax   = (argmax != nullptr);
    out_h.valid        = true;
    return true;
}

} // namespace zwaan::native
