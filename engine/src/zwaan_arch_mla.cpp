// Zwaan Native DeepSeek V2/V3 MLA Validator & Absorbed Attention Builder (Z8.1 / #51).
// Zero llama.cpp dependencies (pure libggml compute ops).
// Grounded in llama.cpp (1579b02) src/models/deepseek2.cpp.

#include "zwaan_arch_desc.h"
#include "zwaan_arch_ops.h"
#include "ggml.h"

#include <cmath>
#include <string>

namespace zwaan::native::detail {

ArchValidationResult validate_mla_arch_and_tensors(
        const NativeGgufModel & model,
        ModelArchDesc &         d) {
    const ModelMetadata & meta = model.metadata();

    if (meta.kv_lora_rank <= 0) {
        return fail_arch("deepseek2 MLA requires positive attention.kv_lora_rank");
    }
    const int64_t hd_k_mla = model.kv_i64(meta.architecture + ".attention.key_length_mla")
                                 .value_or(meta.key_length);
    const int64_t hd_v_mla = model.kv_i64(meta.architecture + ".attention.value_length_mla")
                                 .value_or(meta.value_length);
    const int64_t n_rot = d.rope_dim;
    const int64_t n_qk_nope = hd_k_mla - n_rot;
    if (hd_k_mla <= 0 || hd_v_mla <= 0 || n_rot <= 0 || (n_rot % 2) != 0 || n_qk_nope < 1) {
        return fail_arch("deepseek2 invalid MLA head dims (key_length_mla=" + std::to_string(hd_k_mla) +
                         ", value_length_mla=" + std::to_string(hd_v_mla) +
                         ", rope_dim=" + std::to_string(n_rot) + ")");
    }
    if (meta.q_lora_rank < 0) {
        return fail_arch("deepseek2 invalid attention.q_lora_rank=" + std::to_string(meta.q_lora_rank));
    }

    // Validate grouped MoE routing metadata when enabled.
    if (d.moe.enabled) {
        if (meta.expert_group_count > 1) {
            if (meta.expert_group_used_count <= 0 ||
                meta.expert_group_used_count > meta.expert_group_count ||
                (d.moe.n_expert % meta.expert_group_count) != 0) {
                return fail_arch("deepseek2 invalid grouped MoE routing (experts=" +
                                 std::to_string(d.moe.n_expert) +
                                 ", groups=" + std::to_string(meta.expert_group_count) +
                                 ", group_used=" + std::to_string(meta.expert_group_used_count) + ")");
            }
            d.moe.n_expert_groups = meta.expert_group_count;
            d.moe.n_group_used    = meta.expert_group_used_count;
        }
        const int64_t n_sh = model.kv_i64(meta.architecture + ".expert_shared_count").value_or(0);
        if (n_sh < 0) {
            return fail_arch("deepseek2 invalid expert_shared_count=" + std::to_string(n_sh));
        }
        d.moe.n_expert_shared = n_sh;
        if (n_sh > 0) {
            d.moe.n_ff_shexp        = d.moe.n_ff_exp * n_sh;
            d.moe.has_shared_expert = true;
            d.moe.has_shared_expert_gate = false;
        } else {
            d.moe.has_shared_expert = false;
            d.moe.n_ff_shexp        = 0;
        }
    }

    d.mla.present          = true;
    d.mla.kv_lora_rank     = meta.kv_lora_rank;
    d.mla.q_lora_rank      = meta.q_lora_rank;
    d.mla.key_length_mla   = hd_k_mla;
    d.mla.value_length_mla = hd_v_mla;
    d.mla.qk_rope_head_dim = n_rot;
    d.mla.qk_nope_head_dim = n_qk_nope;
    d.mla.has_split_kv_b   = !d.mla.non_absorbed;

    if (d.mla.non_absorbed) {
        // Non-absorbed MLA (minicpm3.cpp:143-180): expands kv_compressed via attn_kv_b into standard n_head KV cache.
        d.n_head_kv    = d.n_head;
        d.head_dim_k   = hd_k_mla;
        d.head_dim_v   = hd_v_mla;
        d.n_embd_k_gqa = d.n_head * hd_k_mla;
        d.n_embd_v_gqa = d.n_head * hd_v_mla;
        d.head_dim_k_per_layer.assign(static_cast<size_t>(d.n_layers), hd_k_mla);
        d.head_dim_v_per_layer.assign(static_cast<size_t>(d.n_layers), hd_v_mla);
        d.n_head_kv_per_layer.assign(static_cast<size_t>(d.n_layers), d.n_head);
    } else {
        // Absorbed MLA reduces KV cache to 1 latent head:
        //   K = [kv_lora_rank + qk_rope_head_dim, 1, n_tokens]
        //   V = [kv_lora_rank, 1, n_tokens]
        d.n_head_kv    = 1;
        d.head_dim_k   = meta.kv_lora_rank + n_rot;
        d.head_dim_v   = meta.kv_lora_rank;
        d.n_embd_k_gqa = d.head_dim_k;
        d.n_embd_v_gqa = d.head_dim_v;
        d.head_dim_k_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_k);
        d.head_dim_v_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_v);
        d.n_head_kv_per_layer.assign(static_cast<size_t>(d.n_layers), 1);
    }
    d.kv_source_layer.assign(static_cast<size_t>(d.n_layers), -1);

    // Global tensors
    bool present = false;
    int32_t dtype_tmp = -1;
    auto r = check_tensor_2d(model, "token_embd.weight", d.n_embd, d.n_vocab,
                             true, present, d.token_embd_dtype, d.tensor_dtype_counts);
    if (!r) { return r; }
    r = check_tensor_1d(model, "output_norm.weight", d.n_embd, true, true,
                        present, d.tensor_dtype_counts);
    if (!r) { return r; }
    bool has_out = false;
    r = check_tensor_2d(model, "output.weight", d.n_embd, d.n_vocab,
                        false, has_out, d.output_dtype, d.tensor_dtype_counts);
    if (!r) { return r; }
    if (!has_out) {
        d.tie_word_embeddings = true;
        d.output_dtype = d.token_embd_dtype;
    }

    // Per-layer MLA + dense/MoE tensors (deepseek2.cpp:100-156)
    const int64_t q_dim = d.n_head * hd_k_mla;
    const int64_t o_dim = d.n_head * hd_v_mla;
    const int64_t q_lr  = meta.q_lora_rank;
    const int64_t kv_lr = meta.kv_lora_rank;

    d.layer_biases.resize(static_cast<size_t>(d.n_layers));
    for (int64_t il = 0; il < d.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bf = d.layer_biases[static_cast<size_t>(il)];
        bf.has_kv = true;

        r = check_tensor_1d(model, p + "attn_norm.weight", d.n_embd, true, true,
                            bf.has_attn_norm, d.tensor_dtype_counts);
        if (!r) { return r; }

        if (q_lr > 0) {
            bf.has_mla_q_a = true;
            r = check_tensor_2d(model, p + "attn_q_a.weight", d.n_embd, q_lr,
                                true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "attn_q_a_norm.weight", q_lr, true, true,
                                present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "attn_q_b.weight", q_lr, q_dim,
                                true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
        } else {
            r = check_tensor_2d(model, p + "attn_q.weight", d.n_embd, q_dim,
                                true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
        }

        r = check_tensor_2d(model, p + "attn_kv_a_mqa.weight", d.n_embd, kv_lr + n_rot,
                            true, present, dtype_tmp, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, p + "attn_kv_a_norm.weight", kv_lr, true, true,
                            present, d.tensor_dtype_counts);
        if (!r) { return r; }

        if (d.mla.non_absorbed) {
            bf.has_mla_split_kv_b = false;
            bf.has_mla_unsplit_kv_b = true;
            r = check_tensor_2d(model, p + "attn_kv_b.weight", kv_lr, d.n_head * (n_qk_nope + hd_v_mla),
                                true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
        } else {
            const bool has_kb = (model.find_tensor(p + "attn_k_b.weight") != nullptr);
            const bool has_vb = (model.find_tensor(p + "attn_v_b.weight") != nullptr);
            if (!has_kb || !has_vb) {
                if (model.find_tensor(p + "attn_kv_b.weight") != nullptr) {
                    return fail_arch("deepseek2 legacy unsplit '" + p +
                                     "attn_kv_b.weight' is unsupported; provide split attn_k_b/attn_v_b");
                }
                return fail_arch("deepseek2 missing required MLA split tensors '" + p +
                                 "attn_k_b.weight' / 'attn_v_b.weight'");
            }
            bf.has_mla_split_kv_b = true;
            r = check_tensor_3d(model, p + "attn_k_b.weight", n_qk_nope, kv_lr, d.n_head,
                                true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_3d(model, p + "attn_v_b.weight", kv_lr, hd_v_mla, d.n_head,
                                true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
        }

        r = check_tensor_2d(model, p + "attn_output.weight", o_dim, d.n_embd,
                            true, present, dtype_tmp, d.tensor_dtype_counts);
        if (!r) { return r; }

        r = check_tensor_1d(model, p + "ffn_norm.weight", d.n_embd, true, true,
                            bf.has_ffn_norm, d.tensor_dtype_counts);
        if (!r) { return r; }

        if (il < meta.leading_dense_block_count || !d.moe.enabled) {
            r = check_tensor_2d(model, p + "ffn_gate.weight", d.n_embd, d.n_ff,
                                true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "ffn_up.weight", d.n_embd, d.n_ff,
                                true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "ffn_down.weight", d.n_ff, d.n_embd,
                                true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
        } else {
            bf.has_moe = true;
            r = check_tensor_2d(model, p + "ffn_gate_inp.weight", d.n_embd, d.moe.n_expert,
                                true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "exp_probs_b.bias", d.moe.n_expert,
                                false, true, bf.has_moe_exp_probs_b, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (bf.has_moe_exp_probs_b) { d.moe.has_exp_probs_b = true; }

            r = check_tensor_3d(model, p + "ffn_gate_up_exps.weight",
                                d.n_embd, d.moe.n_ff_exp * 2, d.moe.n_expert,
                                false, bf.has_fused_gate_up_exps, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (!bf.has_fused_gate_up_exps) {
                r = check_tensor_3d(model, p + "ffn_gate_exps.weight",
                                    d.n_embd, d.moe.n_ff_exp, d.moe.n_expert,
                                    true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_3d(model, p + "ffn_up_exps.weight",
                                    d.n_embd, d.moe.n_ff_exp, d.moe.n_expert,
                                    true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            r = check_tensor_3d(model, p + "ffn_down_exps.weight",
                                d.moe.n_ff_exp, d.n_embd, d.moe.n_expert,
                                true, present, d.tensor_dtype_counts);
            if (!r) { return r; }

            if (d.moe.has_shared_expert && d.moe.n_ff_shexp > 0) {
                r = check_tensor_2d(model, p + "ffn_gate_shexp.weight", d.n_embd, d.moe.n_ff_shexp,
                                    true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_up_shexp.weight", d.n_embd, d.moe.n_ff_shexp,
                                    true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_down_shexp.weight", d.moe.n_ff_shexp, d.n_embd,
                                    true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                bf.has_shared_expert = true;
            }
        }
    }
    return {true, {}};
}

} // namespace zwaan::native::detail

namespace zwaan::native::mla {

ggml_tensor * build_mla_attention(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        ggml_tensor *         cur,
        const LayerWeights &  lw,
        const ModelArchDesc & arch,
        ggml_tensor *         inp_pos,
        ggml_tensor *         inp_kv_idxs,
        ggml_tensor *         layer_mask,
        ggml_tensor *         kv_k_dst,
        ggml_tensor *         kv_v_dst,
        ggml_tensor *         kv_k_read,
        ggml_tensor *         kv_v_read,
        bool                  use_flash_attn,
        int32_t               n_tokens,
        int32_t               layer_idx,
        ggml_tensor *         rope_factors,
        ggml_tensor *         inp_attn_scale) {
    const int64_t kv_lr    = arch.mla.kv_lora_rank;
    const int64_t n_rot    = arch.mla.qk_rope_head_dim;
    const int64_t n_nope   = arch.mla.qk_nope_head_dim;
    const int64_t hd_k_mla = arch.mla.key_length_mla;
    const int64_t hd_v_mla = arch.mla.value_length_mla;
    const int64_t n_head   = arch.n_head;

    // DeepSeek2 YaRN mscale adjustment matching deepseek2.cpp:434-439.
    // Only cancel ggml_rope_ext's internal (1 + 0.1*log(factor)) when zwaan_arch_desc applied it (ext_factor != 0).
    const auto & rs = arch.rope_scaling;
    const float inv_fs_log = (rs.freq_scale > 0.0f) ? std::log(1.0f / rs.freq_scale) : 0.0f;
    const float attn_factor_org = (rs.ext_factor != 0.0f)
        ? (rs.attn_factor * (1.0f + 0.1f * inv_fs_log))
        : rs.attn_factor;
    const float mscale = attn_factor_org * (1.0f + 0.1f * rs.yarn_log_mul * inv_fs_log);
    const float kq_scale = (mscale * mscale) / std::sqrt(static_cast<float>(hd_k_mla));

    // 1. Query projection (LoRA or Lite direct).
    ggml_tensor * q = nullptr;
    if (lw.wq_a && lw.wq_a_norm && lw.wq_b) {
        q = ggml_mul_mat(ctx, lw.wq_a, cur);
        q = ops::build_norm(ctx, q, lw.wq_a_norm, nullptr, arch.norm_kind, arch.norm_eps);
        q = ggml_mul_mat(ctx, lw.wq_b, q);
    } else {
        q = ggml_mul_mat(ctx, lw.wq, cur);
    }
    q = ggml_reshape_3d(ctx, q, hd_k_mla, n_head, n_tokens);

    // 2. Compressed latent KV + decoupled RoPE key projection.
    ggml_tensor * kv_cmpr_pe = ggml_mul_mat(ctx, lw.wkv_a_mqa, cur);
    ggml_tensor * kv_cmpr = ggml_view_2d(
        ctx, kv_cmpr_pe, kv_lr, n_tokens,
        ggml_row_size(kv_cmpr_pe->type, kv_lr + n_rot), 0);
    ggml_tensor * k_pe = ggml_view_3d(
        ctx, kv_cmpr_pe, n_rot, 1, n_tokens,
        ggml_row_size(kv_cmpr_pe->type, kv_lr + n_rot),
        ggml_row_size(kv_cmpr_pe->type, kv_lr + n_rot),
        ggml_row_size(kv_cmpr_pe->type, kv_lr));

    k_pe = ops::build_rope(ctx, k_pe, inp_pos, rope_factors, arch.rope_mode,
                           n_rot, arch.n_ctx_train, arch.rope_freq_base,
                           arch.rope_freq_scale, nullptr, &rs);
    kv_cmpr = ops::build_norm(ctx, kv_cmpr, lw.wkv_a_norm, nullptr, arch.norm_kind, arch.norm_eps);

    // 3. Decoupled q_nope / q_pe + either non-absorbed expansion (MiniCPM3) or wk_b absorption (DeepSeek2).
    ggml_tensor * q_nope = ggml_view_3d(ctx, q, n_nope, n_head, n_tokens, q->nb[1], q->nb[2], 0);
    ggml_tensor * q_pe   = ggml_view_3d(ctx, q, n_rot,  n_head, n_tokens,
                                        q->nb[1], q->nb[2], ggml_row_size(q->type, n_nope));
    q_pe = ops::build_rope(ctx, q_pe, inp_pos, rope_factors, arch.rope_mode,
                           n_rot, arch.n_ctx_train, arch.rope_freq_base,
                           arch.rope_freq_scale, nullptr, &rs);

    if (arch.mla.non_absorbed && lw.wkv_b) {
        ggml_tensor * Qcur = ggml_concat(ctx, q_nope, q_pe, 0);
        ops::set_indexed_name(Qcur, "Qcur", layer_idx);
        ggml_tensor * kv = ggml_mul_mat(ctx, lw.wkv_b, kv_cmpr);
        const size_t stride_h = ggml_row_size(kv->type, n_nope + hd_v_mla);
        const size_t stride_t = ggml_row_size(kv->type, n_head * (n_nope + hd_v_mla));
        ggml_tensor * k_nope = ggml_view_3d(ctx, kv, n_nope, n_head, n_tokens, stride_h, stride_t, 0);
        ggml_tensor * v_states = ggml_cont(ctx, ggml_view_3d(
            ctx, kv, hd_v_mla, n_head, n_tokens, stride_h, stride_t, ggml_row_size(kv->type, n_nope)));
        ggml_tensor * Kcur = ggml_concat(ctx, k_nope, ggml_repeat_4d(ctx, k_pe, n_rot, n_head, n_tokens, 1), 0);
        ggml_tensor * k_flat = ggml_cont_2d(ctx, Kcur, hd_k_mla * n_head, n_tokens);
        ggml_tensor * v_flat = ggml_reshape_2d(ctx, v_states, hd_v_mla * n_head, n_tokens);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_k_dst, k_flat, inp_kv_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_v_dst, v_flat, inp_kv_idxs));
        ggml_tensor * q4 = ggml_view_4d(ctx, Qcur, Qcur->ne[0], Qcur->ne[1], n_tokens, 1,
                                        Qcur->nb[1], Qcur->nb[2], Qcur->nb[2] * n_tokens, 0);
        ggml_tensor * q_perm = ggml_permute(ctx, q4, 0, 2, 1, 3);
        ggml_tensor * k_perm = ggml_permute(ctx, kv_k_read, 0, 2, 1, 3);
        ggml_tensor * v_perm = ggml_permute(ctx, kv_v_read, 0, 2, 1, 3);
        const float kq_min = 1.0f / std::sqrt(static_cast<float>(hd_k_mla));
        ggml_tensor * out = nullptr;
        if (use_flash_attn) {
            out = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm, layer_mask, kq_min, 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            out = ggml_reshape_2d(ctx, out, hd_v_mla * n_head, n_tokens);
        } else {
            ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, layer_mask, kq_min, 0.0f);
            ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_perm));
            out = ggml_permute(ctx, ggml_mul_mat(ctx, v_t, kq), 0, 2, 1, 3);
            out = ggml_cont_2d(ctx, out, hd_v_mla * n_head, n_tokens);
        }
        out = ggml_mul_mat(ctx, lw.wo, out);
        ops::set_indexed_name(out, "attn_out", layer_idx);
        return out;
    }

    q_nope = ggml_permute(ctx, q_nope, 0, 2, 1, 3);
    ggml_tensor * q_nope_abs = ggml_mul_mat(ctx, lw.wk_b, q_nope);
    q_nope_abs = ggml_permute(ctx, q_nope_abs, 0, 2, 1, 3);

    ggml_tensor * Qcur = ggml_concat(ctx, q_nope_abs, q_pe, 0);
    if (inp_attn_scale) {
        Qcur = ggml_mul(ctx, Qcur, inp_attn_scale);
        ops::set_indexed_name(Qcur, "Qcur_attn_temp_scaled", layer_idx);
    }
    ops::set_indexed_name(Qcur, "Qcur", layer_idx);

    kv_cmpr = ggml_reshape_3d(ctx, kv_cmpr, kv_lr, 1, n_tokens);
    ggml_tensor * Kcur = ggml_concat(ctx, kv_cmpr, k_pe, 0);
    ggml_tensor * Vcur = kv_cmpr;
    ops::set_indexed_name(Kcur, "Kcur", layer_idx);
    ops::set_indexed_name(Vcur, "Vcur", layer_idx);

    // 4. Write compressed latent KV cache (1 head).
    ggml_tensor * k_flat = ggml_reshape_2d(ctx, Kcur, kv_lr + n_rot, n_tokens);
    ggml_tensor * v_flat = ggml_reshape_2d(ctx, Vcur, kv_lr, n_tokens);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_k_dst, k_flat, inp_kv_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_v_dst, v_flat, inp_kv_idxs));

    // 5. Absorbed MQA attention + wv_b decompression (llama-graph.cpp:3381-3478).
    ggml_tensor * q4 = ggml_view_4d(
        ctx, Qcur, Qcur->ne[0], Qcur->ne[1], n_tokens, 1,
        Qcur->nb[1], Qcur->nb[2], Qcur->nb[2] * n_tokens, 0);
    ggml_tensor * q_perm = ggml_permute(ctx, q4, 0, 2, 1, 3);
    ggml_tensor * k_perm = ggml_permute(ctx, kv_k_read, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, kv_v_read, 0, 2, 1, 3);

    ggml_tensor * out = nullptr;
    if (use_flash_attn) {
        out = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm, layer_mask, kq_scale, 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        out = ggml_permute(ctx, out, 0, 2, 1, 3);
        out = ggml_mul_mat(ctx, lw.wv_b, out);
        out = ggml_permute(ctx, out, 0, 2, 1, 3);
        out = ggml_cont_2d(ctx, out, hd_v_mla * n_head, n_tokens);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx, kq, layer_mask, kq_scale, 0.0f);
        ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_perm));
        ggml_tensor * kqv = ggml_mul_mat(ctx, v_t, kq);
        kqv = ggml_mul_mat(ctx, lw.wv_b, kqv);
        out = ggml_permute(ctx, kqv, 0, 2, 1, 3);
        out = ggml_cont_2d(ctx, out, hd_v_mla * n_head, n_tokens);
    }

    out = ggml_mul_mat(ctx, lw.wo, out);
    ops::set_indexed_name(out, "attn_out", layer_idx);
    return out;
}

} // namespace zwaan::native::mla
