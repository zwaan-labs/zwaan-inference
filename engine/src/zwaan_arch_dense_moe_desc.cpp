// Zwaan Native Dense & MoE Tensor Layout Validator (split from zwaan_arch_desc.cpp).
// Zero llama.cpp dependencies (links against zwaan_native_core + libggml-base only).

#include "zwaan_arch_desc.h"
#include "ggml.h"

#include <sstream>

namespace zwaan::native::detail {

ArchValidationResult fail_arch(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

bool is_valid_ggml_weight_type(int32_t type_id) {
    if (type_id < 0 || type_id >= static_cast<int32_t>(GGML_TYPE_COUNT)) {
        return false;
    }
    const auto t = static_cast<ggml_type>(type_id);
    // Z8.2 probe (#14): MXFP4 lacks verified ggml_mul_mat_id / real weights locally;
    // NVFP4 and F8_E4M3 require ggml_mul_mat_ext + scale tensor (plain mul_mat aborts).
    if (t == GGML_TYPE_MXFP4 || t == GGML_TYPE_NVFP4 || t == GGML_TYPE_F8_E4M3) {
        return false;
    }
    if (ggml_type_size(t) == 0 || ggml_blck_size(t) <= 0) {
        return false;
    }
    return true;
}

bool is_valid_norm_or_bias_type(int32_t type_id) {
    if (!is_valid_ggml_weight_type(type_id)) { return false; }
    const auto t = static_cast<ggml_type>(type_id);
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

ArchValidationResult check_tensor_1d(
        const NativeGgufModel &           model,
        const std::string &               name,
        int64_t                           expected_ne0,
        bool                              required,
        bool                              must_be_dense_float,
        bool &                            out_present,
        std::map<std::string, uint32_t> & dtype_counts) {
    out_present = false;
    const TensorDesc * td = model.find_tensor(name);
    if (!td) {
        if (required) {
            return fail_arch("missing required tensor '" + name + "'");
        }
        return {true, {}};
    }
    if (td->n_dims != 1 || td->ne[0] != expected_ne0) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' shape mismatch: expected [" << expected_ne0
            << "] (1D), got n_dims=" << td->n_dims << " [" << td->ne[0] << ", " << td->ne[1] << "]";
        return fail_arch(oss.str());
    }
    if (must_be_dense_float ? !is_valid_norm_or_bias_type(td->quant.type_id)
                            : !is_valid_ggml_weight_type(td->quant.type_id)) {
        return fail_arch("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    out_present = true;
    dtype_counts[td->quant.type_name]++;
    return {true, {}};
}

ArchValidationResult check_tensor_2d(
        const NativeGgufModel &           model,
        const std::string &               name,
        int64_t                           expected_ne0,
        int64_t                           expected_ne1,
        bool                              required,
        bool &                            out_present,
        int32_t &                         out_dtype,
        std::map<std::string, uint32_t> & dtype_counts) {
    out_present = false;
    out_dtype   = -1;
    const TensorDesc * td = model.find_tensor(name);
    if (!td) {
        if (required) {
            return fail_arch("missing required tensor '" + name + "'");
        }
        return {true, {}};
    }
    if (td->n_dims != 2 || td->ne[0] != expected_ne0 || td->ne[1] != expected_ne1) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' shape mismatch: expected [" << expected_ne0
            << ", " << expected_ne1 << "] (2D), got n_dims=" << td->n_dims
            << " [" << td->ne[0] << ", " << td->ne[1] << "]";
        return fail_arch(oss.str());
    }
    if (!is_valid_ggml_weight_type(td->quant.type_id)) {
        return fail_arch("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    const int64_t blck = ggml_blck_size(static_cast<ggml_type>(td->quant.type_id));
    if (blck <= 0 || (expected_ne0 % blck) != 0) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' ne[0]=" << expected_ne0
            << " is not divisible by dtype '" << td->quant.type_name << "' block size " << blck;
        return fail_arch(oss.str());
    }
    out_present = true;
    out_dtype   = td->quant.type_id;
    dtype_counts[td->quant.type_name]++;
    return {true, {}};
}

ArchValidationResult check_tensor_3d(
        const NativeGgufModel &           model,
        const std::string &               name,
        int64_t                           expected_ne0,
        int64_t                           expected_ne1,
        int64_t                           expected_ne2,
        bool                              required,
        bool &                            out_present,
        std::map<std::string, uint32_t> & dtype_counts) {
    out_present = false;
    const TensorDesc * td = model.find_tensor(name);
    if (!td) {
        if (required) {
            return fail_arch("missing required tensor '" + name + "'");
        }
        return {true, {}};
    }
    if (td->n_dims != 3 || td->ne[0] != expected_ne0 ||
        td->ne[1] != expected_ne1 || td->ne[2] != expected_ne2) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' shape mismatch: expected [" << expected_ne0
            << ", " << expected_ne1 << ", " << expected_ne2 << "] (3D), got n_dims="
            << td->n_dims << " [" << td->ne[0] << ", " << td->ne[1] << ", " << td->ne[2] << "]";
        return fail_arch(oss.str());
    }
    if (!is_valid_ggml_weight_type(td->quant.type_id)) {
        return fail_arch("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    const int64_t blck = ggml_blck_size(static_cast<ggml_type>(td->quant.type_id));
    if (blck <= 0 || (expected_ne0 % blck) != 0) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' ne[0]=" << expected_ne0
            << " is not divisible by dtype '" << td->quant.type_name << "' block size " << blck;
        return fail_arch(oss.str());
    }
    out_present = true;
    dtype_counts[td->quant.type_name]++;
    return {true, {}};
}

ArchValidationResult validate_dense_moe_arch_and_tensors(
        const NativeGgufModel & model,
        ModelArchDesc &         out_desc) {
    const ModelMetadata & meta = model.metadata();
    const bool is_gemma4_any = (out_desc.kind == ArchKind::Gemma4Dense || out_desc.kind == ArchKind::Gemma4Moe);

    // Validate global tensors before any allocation.
    bool present = false;
    int32_t dtype_tmp = -1;
    const bool has_tok_embd_tensor = (model.find_tensor("token_embd.weight") != nullptr);
    const std::string tok_name = (!has_tok_embd_tensor && out_desc.tok_embd_fallback_out)
        ? "output.weight" : "token_embd.weight";
    auto r = check_tensor_2d(model, tok_name, out_desc.n_embd, out_desc.n_vocab,
                             true, present, out_desc.token_embd_dtype, out_desc.tensor_dtype_counts);
    if (!r) { return r; }

    if (out_desc.use_pos_embd) {
        r = check_tensor_2d(model, "position_embd.weight", out_desc.n_embd, out_desc.n_ctx_train,
                            !out_desc.pos_embd_optional, out_desc.has_pos_embd, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
    }
    if (out_desc.has_tok_norm) {
        r = check_tensor_1d(model, "token_embd_norm.weight", out_desc.n_embd, true, true,
                            present, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, "token_embd_norm.bias", out_desc.n_embd, true, true,
                            present, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
    }

    if (out_desc.has_output_norm) {
        r = check_tensor_1d(model, "output_norm.weight", out_desc.n_embd,
                            !out_desc.output_norm_optional, true,
                            present, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, "output_norm.bias", out_desc.n_embd, false, true,
                            out_desc.has_output_norm_bias, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
    }

    bool has_output_w = false;
    const int64_t out_vocab = (out_desc.n_vocab_out > 0) ? out_desc.n_vocab_out : out_desc.n_vocab;
    r = check_tensor_2d(model, "output.weight", out_desc.n_embd, out_vocab,
                        out_desc.n_vocab_out > 0, has_output_w, out_desc.output_dtype, out_desc.tensor_dtype_counts);
    if (!r) { return r; }
    if (!has_output_w) {
        out_desc.tie_word_embeddings = true;
        out_desc.output_dtype = out_desc.token_embd_dtype;
    }

    r = check_tensor_1d(model, "output.bias", out_desc.n_vocab, false, true,
                        out_desc.has_output_bias, out_desc.tensor_dtype_counts);
    if (!r) { return r; }

    if (out_desc.ple_dim > 0) {
        r = check_tensor_2d(model, "per_layer_token_embd.weight",
                            out_desc.ple_dim * out_desc.n_layers, out_desc.n_vocab,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(model, "per_layer_model_proj.weight",
                            out_desc.n_embd, out_desc.ple_dim * out_desc.n_layers,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, "per_layer_proj_norm.weight",
                            out_desc.ple_dim, true, true, present, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
    }

    if (model.find_tensor("rope_freqs.weight") != nullptr) {
        r = check_tensor_1d(model, "rope_freqs.weight", out_desc.rope_dim / 2, true, true,
                            present, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        out_desc.rope_scaling.has_rope_freqs = true;
    }
    const bool check_longrope = (out_desc.rope_scaling.type == RopeScalingType::LongRope ||
                               out_desc.kind == ArchKind::Phi3 || out_desc.kind == ArchKind::PhiMoe ||
                               out_desc.kind == ArchKind::Mistral3);
    if (check_longrope) {
        bool has_rl = false, has_rs = false;
        r = check_tensor_1d(model, "rope_factors_long.weight", out_desc.rope_dim / 2,
                            false, true, has_rl, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, "rope_factors_short.weight", out_desc.rope_dim / 2,
                            false, true, has_rs, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        if (has_rl || has_rs) {
            out_desc.rope_scaling.has_longrope_factors = true;
        }
    }

    // Validate every transformer layer's tensors.
    const bool req_pre_norm  = (out_desc.residual_style != ResidualStyle::PostNorm) &&
                               !out_desc.attn_norm_optional && !out_desc.norm_no_weight;
    const bool req_ffn_norm  = (out_desc.residual_style != ResidualStyle::PostNorm) &&
                               !out_desc.ffn_norm_optional && !out_desc.norm_no_weight;
    const bool req_post_norm = (out_desc.residual_style != ResidualStyle::PreNorm);
    const bool is_oai_moe    = (out_desc.kind == ArchKind::OpenAiMoe);
    const bool is_non_gated  = (out_desc.ffn_act == FfnActivation::Gelu ||
                                out_desc.ffn_act == FfnActivation::ReluSqr ||
                                out_desc.ffn_act == FfnActivation::XIelu);
    const bool req_exp_probs_b = (out_desc.kind == ArchKind::Glm4Moe ||
                                  out_desc.kind == ArchKind::MiniMaxM2 ||
                                  out_desc.exp_probs_b_required);
    const int64_t n_val_layers = (out_desc.n_loops > 1 && out_desc.n_phys_layers > 0)
        ? out_desc.n_phys_layers : out_desc.n_layers;

    out_desc.layer_biases.resize(static_cast<size_t>(out_desc.n_layers));
    for (int64_t il = 0; il < n_val_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bf = out_desc.layer_biases[static_cast<size_t>(il)];
        const int64_t hd_k = out_desc.head_dim_k_at(il);
        const int64_t hd_v = out_desc.head_dim_v_at(il);
        const int64_t n_head_l = out_desc.head_at(il);
        const int64_t hkv_l = out_desc.head_kv_at(il);
        const int64_t raw_ff_l = out_desc.ff_at(il);
        const int64_t n_ff_l = out_desc.qwen1_half_ff ? (raw_ff_l / 2) : raw_ff_l;
        const int64_t n_ff_exp_l = out_desc.ff_exp_at(il);
        const int64_t q_dim_l = n_head_l * hd_k;
        const int64_t kv_k_l  = hkv_l * hd_k;
        const int64_t kv_v_l  = hkv_l * hd_v;
        const bool skip_attn_l = (out_desc.allow_zero_attn_or_ffn && n_head_l == 0);
        const bool linear_attn_l = (out_desc.allow_zero_attn_or_ffn && n_head_l > 0 && hkv_l == 0);
        const bool has_kv_l   = !skip_attn_l && !linear_attn_l && (out_desc.kv_source_at(il) < 0);
        bf.has_kv = has_kv_l;
        const int64_t q_norm_dim = out_desc.qk_norm_full_width ? q_dim_l : hd_k;
        const int64_t k_norm_dim = (out_desc.kind == ArchKind::Olmoe)
            ? out_desc.n_embd
            : (out_desc.qk_norm_full_width ? kv_k_l : hd_k);

        if (out_desc.kind == ArchKind::Mistral3 &&
            model.find_tensor(p + "ffn_norm_ada_down.weight") != nullptr) {
            return fail_arch("mistral3 Voxtral ada RMS norm ('" + p +
                             "ffn_norm_ada_down.weight') is unsupported");
        }

        if (!out_desc.norm_no_weight && !skip_attn_l) {
            r = check_tensor_1d(model, p + "attn_norm.weight", out_desc.n_embd,
                                req_pre_norm || linear_attn_l, true,
                                bf.has_attn_norm, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "attn_norm.bias", out_desc.n_embd, false, true,
                                bf.has_attn_norm_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        }
        if (out_desc.kind == ArchKind::Falcon) {
            r = check_tensor_1d(model, p + "attn_norm_2.weight", out_desc.n_embd, false, true,
                                bf.has_attn_norm_2, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "attn_norm_2.bias", out_desc.n_embd, false, true,
                                bf.has_attn_norm_2_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        }

        // Support fused attn_qkv.weight (phi3/phimoe/mistral3/openai-moe/qwen/plamo3) OR separate attn_q/k/v.weight.
        if (skip_attn_l) {
            bf.has_v_weight = false;
        } else if (linear_attn_l) {
            bf.has_v_weight = false;
            r = check_tensor_2d(model, p + "attn_output.weight", out_desc.n_embd, out_desc.n_embd,
                                true, present, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "attn_output.bias", out_desc.n_embd, false, true,
                                bf.has_o_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        } else {
            if (has_kv_l) {
                r = check_tensor_2d(model, p + "attn_qkv.weight", out_desc.n_embd, q_dim_l + kv_k_l + kv_v_l,
                                    false, bf.has_fused_qkv, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }
            if (bf.has_fused_qkv) {
                r = check_tensor_1d(model, p + "attn_qkv.bias", q_dim_l + kv_k_l + kv_v_l, false, true,
                                    bf.has_q_bias, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                bf.has_v_weight = false;
            } else {
                r = check_tensor_2d(model, p + "attn_q.weight", out_desc.n_embd, q_dim_l,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "attn_q.bias", q_dim_l, false, true,
                                    bf.has_q_bias, out_desc.tensor_dtype_counts);
                if (!r) { return r; }

                if (has_kv_l) {
                    r = check_tensor_2d(model, p + "attn_k.weight", out_desc.n_embd, kv_k_l,
                                        true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }
                    r = check_tensor_1d(model, p + "attn_k.bias", kv_k_l, false, true,
                                        bf.has_k_bias, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }

                    r = check_tensor_2d(model, p + "attn_v.weight", out_desc.n_embd, kv_v_l,
                                        !is_gemma4_any, bf.has_v_weight, dtype_tmp, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }
                    r = check_tensor_1d(model, p + "attn_v.bias", kv_v_l, false, true,
                                        bf.has_v_bias, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }
                } else {
                    bf.has_v_weight = false;
                }
            }

            r = check_tensor_2d(model, p + "attn_output.weight", q_dim_l, out_desc.n_embd,
                                true, present, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "attn_output.bias", out_desc.n_embd,
                                is_oai_moe || out_desc.use_wo_bias_req, true,
                                bf.has_o_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }

            r = check_tensor_1d(model, p + "attn_sinks.weight", n_head_l,
                                is_oai_moe || out_desc.kind == ArchKind::GraniteSwa, true,
                                bf.has_attn_sinks, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            if (out_desc.attn_gate_kind != 0) {
                const int64_t g_dim = (out_desc.attn_gate_kind == 1) ? n_head_l : q_dim_l;
                r = check_tensor_2d(model, p + "attn_gate.weight", out_desc.n_embd, g_dim,
                                    !out_desc.attn_gate_optional, bf.has_attn_gate,
                                    dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }
        }

        if (out_desc.use_qk_norm && !out_desc.qk_norm_no_weight) {
            const bool req_qk = !out_desc.qk_norm_optional;
            if (out_desc.qk_norm_per_head_2d) {
                r = check_tensor_2d(model, p + "attn_q_norm.weight", hd_k, n_head_l, req_qk,
                                    bf.has_q_norm, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                if (has_kv_l) {
                    r = check_tensor_2d(model, p + "attn_k_norm.weight", hd_k, hkv_l, req_qk,
                                        bf.has_k_norm, dtype_tmp, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }
                }
            } else {
                r = check_tensor_1d(model, p + "attn_q_norm.weight", q_norm_dim, req_qk, true,
                                    bf.has_q_norm, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                if (out_desc.kind == ArchKind::Mpt) {
                    r = check_tensor_1d(model, p + "attn_q_norm.bias", q_norm_dim, false, true,
                                        bf.has_q_norm_bias, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }
                }
                if (has_kv_l) {
                    r = check_tensor_1d(model, p + "attn_k_norm.weight", k_norm_dim, req_qk, true,
                                        bf.has_k_norm, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }
                    if (out_desc.kind == ArchKind::Mpt) {
                        r = check_tensor_1d(model, p + "attn_k_norm.bias", k_norm_dim, false, true,
                                            bf.has_k_norm_bias, out_desc.tensor_dtype_counts);
                        if (!r) { return r; }
                    }
                }
            }
        }

        if (is_gemma4_any) {
            if (!out_desc.is_swa_layer[static_cast<size_t>(il)] && model.find_tensor("rope_freqs.weight") != nullptr) {
                bf.has_rope_freqs = true;
            }
            r = check_tensor_1d(model, p + "layer_output_scale.weight", 1, false, true,
                                bf.has_out_scale, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        } else if (out_desc.rope_scaling.has_rope_freqs) {
            bf.has_rope_freqs = true;
        }

        if (req_post_norm || is_oai_moe || out_desc.has_attn_post_norm_only) {
            if (out_desc.attn_post_use_attn_out_norm) {
                bf.has_attn_out_norm_as_post = true;
                r = check_tensor_1d(model, p + "attn_output_norm.weight", out_desc.n_embd, true, true,
                                    bf.has_attn_post_norm, out_desc.tensor_dtype_counts);
            } else {
                r = check_tensor_1d(model, p + "post_attention_norm.weight", out_desc.n_embd, true, true,
                                    bf.has_attn_post_norm, out_desc.tensor_dtype_counts);
            }
            if (!r) { return r; }
        }

        if (out_desc.allow_zero_attn_or_ffn && n_ff_l == 0 && !out_desc.moe.enabled) {
            if (bf.has_q_bias || bf.has_k_bias || bf.has_v_bias) { out_desc.any_qkv_bias = true; }
            if (bf.has_o_bias) { out_desc.any_wo_bias = true; }
            continue;
        }

        if (!is_oai_moe && !out_desc.norm_no_weight) {
            if (out_desc.ffn_use_attn_out_norm) {
                bf.has_attn_out_norm_as_ffn = true;
                r = check_tensor_1d(model, p + "attn_output_norm.weight", out_desc.n_embd, true, true,
                                    bf.has_ffn_norm, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            } else {
                r = check_tensor_1d(model, p + "ffn_norm.weight", out_desc.n_embd, req_ffn_norm, true,
                                    bf.has_ffn_norm, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "ffn_norm.bias", out_desc.n_embd, false, true,
                                    bf.has_ffn_norm_bias, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }
        }
        if (out_desc.parallel_moe_from_inp) {
            r = check_tensor_1d(model, p + "ffn_norm_exps.weight", out_desc.n_embd, true, true,
                                bf.has_ffn_norm_exps, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        }

        // Check MoE vs dense FFN per layer (allows mixed leading dense + interleaved MoE layers).
        bool has_router = false;
        const bool expect_router = out_desc.moe_detect_by_tensor
            ? false
            : (out_desc.moe_layer_step > 0
                ? (il >= meta.leading_dense_block_count && ((il + 1) % out_desc.moe_layer_step) == 0)
                : (il >= meta.leading_dense_block_count));
        if (out_desc.moe.enabled) {
            r = check_tensor_2d(model, p + "ffn_gate_inp.weight", out_desc.n_embd, out_desc.moe.n_expert,
                                expect_router,
                                has_router, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        } else if (model.find_tensor(p + "ffn_gate_inp.weight") != nullptr) {
            return fail_arch("unexpected MoE router tensor '" + p + "ffn_gate_inp.weight' in dense architecture '" +
                             meta.architecture + "'");
        }

        if (out_desc.moe.enabled && has_router) {
            bf.has_moe = true;
            r = check_tensor_1d(model, p + "ffn_gate_inp.bias", out_desc.moe.n_expert, is_oai_moe, true,
                                bf.has_moe_router_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "exp_probs_b.bias", out_desc.moe.n_expert, req_exp_probs_b, true,
                                bf.has_moe_exp_probs_b, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            if (bf.has_moe_exp_probs_b) { out_desc.moe.has_exp_probs_b = true; }
            r = check_tensor_2d(model, p + "ffn_gate_exps.bias", n_ff_exp_l, out_desc.moe.n_expert,
                                is_oai_moe, bf.has_moe_gate_exp_bias, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "ffn_up_exps.bias", n_ff_exp_l, out_desc.moe.n_expert,
                                is_oai_moe, bf.has_moe_up_exp_bias, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "ffn_down_exps.bias", out_desc.n_embd, out_desc.moe.n_expert,
                                is_oai_moe, bf.has_moe_down_exp_bias, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }

            r = check_tensor_3d(model, p + "ffn_gate_up_exps.weight",
                                out_desc.n_embd, n_ff_exp_l * 2, out_desc.moe.n_expert,
                                false, bf.has_fused_gate_up_exps, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            if (!bf.has_fused_gate_up_exps) {
                r = check_tensor_3d(model, p + "ffn_gate_exps.weight",
                                    out_desc.n_embd, n_ff_exp_l, out_desc.moe.n_expert,
                                    true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_3d(model, p + "ffn_up_exps.weight",
                                    out_desc.n_embd, n_ff_exp_l, out_desc.moe.n_expert,
                                    true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }
            r = check_tensor_3d(model, p + "ffn_down_exps.weight",
                                n_ff_exp_l, out_desc.n_embd, out_desc.moe.n_expert,
                                true, present, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "ffn_down_exps.scale", out_desc.moe.n_expert,
                                false, true, bf.has_down_exps_scale, out_desc.tensor_dtype_counts);
            if (!r) { return r; }

            if (out_desc.kind == ArchKind::Gemma4Moe) {
                r = check_tensor_1d(model, p + "ffn_gate_inp.scale", out_desc.n_embd,
                                    true, true, bf.has_moe_router_scale, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "pre_ffw_norm_2.weight", out_desc.n_embd,
                                    true, true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "post_ffw_norm_1.weight", out_desc.n_embd,
                                    true, true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "post_ffw_norm_2.weight", out_desc.n_embd,
                                    true, true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                bf.has_gemma4_moe_norms = true;
                // Gemma 4 MoE executes a parallel shared dense FFN alongside routed experts.
                r = check_tensor_2d(model, p + "ffn_gate.weight", out_desc.n_embd, n_ff_l,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_up.weight", out_desc.n_embd, n_ff_l,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_down.weight", n_ff_l, out_desc.n_embd,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }

            if (out_desc.parallel_moe_from_inp ||
                (out_desc.grok_moe_dense_blend && model.find_tensor(p + "ffn_up.weight") != nullptr)) {
                const int64_t d_ff = out_desc.parallel_moe_from_inp ? out_desc.n_embd : n_ff_l;
                r = check_tensor_2d(model, p + "ffn_gate.weight", out_desc.n_embd, d_ff,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_up.weight", out_desc.n_embd, d_ff,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_down.weight", d_ff, out_desc.n_embd,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                bf.has_dense_ffn_with_moe = true;
            }

            const int64_t sh_ff_l = (out_desc.kind == ArchKind::Llama4) ? n_ff_exp_l : out_desc.moe.n_ff_shexp;
            if (out_desc.moe.has_shared_expert && sh_ff_l > 0) {
                const bool req_sh = !out_desc.shexp_optional;
                if (out_desc.moe.has_fused_shexp_up) {
                    r = check_tensor_2d(model, p + "ffn_up_shexp.weight", out_desc.n_embd, sh_ff_l * 2,
                                        req_sh, bf.has_fused_shexp_up, dtype_tmp, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }
                    if (bf.has_fused_shexp_up) {
                        r = check_tensor_2d(model, p + "ffn_down_shexp.weight", sh_ff_l, out_desc.n_embd,
                                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                        if (!r) { return r; }
                        bf.has_shared_expert = true;
                    }
                } else {
                    r = check_tensor_2d(model, p + "ffn_gate_shexp.weight", out_desc.n_embd, sh_ff_l,
                                        req_sh, bf.has_shared_expert, dtype_tmp, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }
                    if (bf.has_shared_expert) {
                        r = check_tensor_2d(model, p + "ffn_up_shexp.weight", out_desc.n_embd, sh_ff_l,
                                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                        if (!r) { return r; }
                        r = check_tensor_2d(model, p + "ffn_down_shexp.weight", sh_ff_l, out_desc.n_embd,
                                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                        if (!r) { return r; }
                        if (out_desc.moe.has_shared_expert_gate) {
                            r = check_tensor_1d(model, p + "ffn_gate_inp_shexp.weight", out_desc.n_embd,
                                                true, true, bf.has_shared_expert_gate, out_desc.tensor_dtype_counts);
                            if (!r) { return r; }
                        }
                    }
                }
            }
            if (out_desc.kind == ArchKind::GroveMoe && out_desc.moe.n_group_experts > 0) {
                const int64_t n_ch = out_desc.moe.n_expert / out_desc.moe.n_group_experts;
                const int64_t ff_ch = out_desc.moe.n_ff_chexp;
                r = check_tensor_3d(model, p + "ffn_gate_chexps.weight", out_desc.n_embd, ff_ch, n_ch,
                                    true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_3d(model, p + "ffn_up_chexps.weight", out_desc.n_embd, ff_ch, n_ch,
                                    true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_3d(model, p + "ffn_down_chexps.weight", ff_ch, out_desc.n_embd, n_ch,
                                    true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                bf.has_chexps = true;
            }
        } else {
            // Support fused ffn_up.weight [n_embd, 2 * n_ff] (phi3/chatglm/glm4), non-gated (Gelu/ReluSqr), OR separate gate+up.
            if ((out_desc.kind == ArchKind::Phi3 || out_desc.use_fused_ffn_up_always) &&
                model.find_tensor(p + "ffn_gate.weight") == nullptr) {
                r = check_tensor_2d(model, p + "ffn_up.weight", out_desc.n_embd, n_ff_l * 2,
                                    true, bf.has_fused_ffn_up, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }
            if (bf.has_fused_ffn_up) {
                r = check_tensor_1d(model, p + "ffn_up.bias", n_ff_l * 2, false, true,
                                    bf.has_ffn_up_bias, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            } else if (is_non_gated) {
                r = check_tensor_2d(model, p + "ffn_up.weight", out_desc.n_embd, n_ff_l,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "ffn_up.bias", n_ff_l, false, true,
                                    bf.has_ffn_up_bias, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            } else {
                r = check_tensor_2d(model, p + "ffn_gate.weight", out_desc.n_embd, n_ff_l,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "ffn_gate.bias", n_ff_l, false, true,
                                    bf.has_ffn_gate_bias, out_desc.tensor_dtype_counts);
                if (!r) { return r; }

                r = check_tensor_2d(model, p + "ffn_up.weight", out_desc.n_embd, n_ff_l,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "ffn_up.bias", n_ff_l, false, true,
                                    bf.has_ffn_up_bias, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }

            r = check_tensor_2d(model, p + "ffn_down.weight", n_ff_l, out_desc.n_embd,
                                true, present, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "ffn_down.bias", out_desc.n_embd, false, true,
                                bf.has_ffn_down_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        }

        if (req_post_norm) {
            if (out_desc.ffn_post_use_layer_out_norm && model.find_tensor(p + "layer_out_norm.weight") != nullptr) {
                bf.has_layer_out_norm_as_post = true;
                r = check_tensor_1d(model, p + "layer_out_norm.weight", out_desc.n_embd, true, true,
                                    bf.has_ffn_post_norm, out_desc.tensor_dtype_counts);
            } else {
                r = check_tensor_1d(model, p + "post_ffw_norm.weight", out_desc.n_embd, true, true,
                                    bf.has_ffn_post_norm, out_desc.tensor_dtype_counts);
            }
            if (!r) { return r; }
        }

        if (out_desc.ple_dim > 0) {
            r = check_tensor_2d(model, p + "inp_gate.weight", out_desc.n_embd, out_desc.ple_dim,
                                true, present, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "proj.weight", out_desc.ple_dim, out_desc.n_embd,
                                true, present, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "post_norm.weight", out_desc.n_embd,
                                true, true, present, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            bf.has_ple = true;
        }

        if (bf.has_q_bias || bf.has_k_bias || bf.has_v_bias) {
            out_desc.any_qkv_bias = true;
        }
        if (bf.has_o_bias) {
            out_desc.any_wo_bias = true;
        }
    }
    if (out_desc.n_loops > 1 && out_desc.n_phys_layers > 0) {
        for (int64_t j = 1; j < out_desc.n_loops; ++j) {
            for (int64_t i = 0; i < out_desc.n_phys_layers; ++i) {
                out_desc.layer_biases[static_cast<size_t>(i + j * out_desc.n_phys_layers)] =
                    out_desc.layer_biases[static_cast<size_t>(i)];
            }
        }
    }

    return {true, {}};
}

} // namespace zwaan::native::detail
