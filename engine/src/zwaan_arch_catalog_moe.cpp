// Zwaan Native MoE & Meta Llama 4 Architecture Catalog (Z10-Final).
// Metadata-driven composable profiles grounded in llama.cpp (1579b02) src/models/*.cpp.
// Zero llama.cpp dependencies (links against zwaan_native_core + libggml-base only).

#include "zwaan_arch_desc.h"

#include <cmath>
#include <string>

namespace zwaan::native::detail {

bool allow_catalog_grouped_moe(const std::string & arch) {
    return arch == "deepseek2" || arch == "glm4moe" ||
           arch == "minimax-m2" || arch == "bailingmoe2";
}

bool catalog_moe_uses_n_ff_directly(ArchKind kind) {
    return kind == ArchKind::Granite    || kind == ArchKind::Grok      ||
           kind == ArchKind::Arctic     || kind == ArchKind::MiniMaxM2 ||
           kind == ArchKind::HunyuanMoe || kind == ArchKind::Dbrx      ||
           kind == ArchKind::Llama4;
}

bool try_map_catalog_moe_profile(
        const NativeGgufModel & model,
        ModelArchDesc &         d,
        std::string &           err,
        bool &                  handled) {
    handled = false;
    const ModelMetadata & meta = model.metadata();
    const std::string & a = meta.architecture;
    const bool is_moe = (meta.expert_count > 0 || meta.expert_used_count > 0);
    auto require_moe = [&]() -> bool {
        if (!is_moe) {
            err = a + " requires expert_count > 0 and expert_used_count > 0";
            handled = true;
            return false;
        }
        return true;
    };

    if (a == "llama4") {
        // MobileLLM-R1 GGUFs use general.architecture="llama4" with expert_count=0 (dense FFN).
        d.kind               = ArchKind::Llama4;
        d.rope_mode          = RopeMode::Normal;
        d.ffn_act            = FfnActivation::SwiGlu;
        d.use_qk_norm        = (meta.expert_count != 128); // llama4.cpp:45
        d.qk_norm_no_weight  = true;
        d.qk_norm_after_rope = true; // llama4.cpp:170-173 L2Norm after RoPE
        if (is_moe) {
            d.moe.enabled                = true;
            d.moe.gating                 = MoeGatingFunc::Sigmoid;
            d.moe.norm_weights           = false;
            d.moe.has_shared_expert      = true;
            d.moe.has_shared_expert_gate = false;
            d.moe_layer_step             = model.kv_i64(a + ".interleave_moe_layer_step").value_or(1);
        } else {
            d.moe.enabled    = false;
            d.moe_layer_step = 0;
        }
        handled = true;
        return true;
    }
    if (a == "glm4moe") {
        if (!require_moe()) { return false; }
        d.kind                     = ArchKind::Glm4Moe;
        d.rope_mode                = RopeMode::Neox;
        d.ffn_act                  = FfnActivation::SwiGlu;
        d.has_attn_post_norm_only  = true;
        d.attn_post_norm_after_res = true;
        d.ffn_norm_optional        = true;
        d.use_qk_norm              = true;
        d.qk_norm_optional         = true;
        d.moe.enabled              = true;
        d.moe.gating               = MoeGatingFunc::Sigmoid;
        d.moe.norm_weights         = meta.has_expert_weights_norm ? meta.expert_weights_norm : false;
        d.moe.has_exp_probs_b      = true;
        d.moe.has_shared_expert    = true;
        handled = true;
        return true;
    }
    if (a == "deepseek") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::DeepSeek1;
        d.rope_mode             = RopeMode::Normal;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Softmax;
        d.moe.norm_weights      = false;
        d.moe.has_shared_expert = true;
        handled = true;
        return true;
    }
    if (a == "minimax-m2") {
        if (!require_moe()) { return false; }
        d.kind               = ArchKind::MiniMaxM2;
        d.rope_mode          = RopeMode::Neox;
        d.ffn_act            = FfnActivation::SwiGlu;
        d.use_qk_norm        = true;
        d.qk_norm_full_width = true;
        d.moe.enabled        = true;
        d.moe.gating         = MoeGatingFunc::Sigmoid;
        d.moe.norm_weights   = true;
        d.moe.has_exp_probs_b = true;
        handled = true;
        return true;
    }
    if (a == "hunyuan-dense") {
        if (is_moe) {
            err = "hunyuan-dense model declares MoE experts; use architecture 'hunyuan-moe'";
            handled = true;
            return false;
        }
        d.kind               = ArchKind::HunyuanDense;
        d.rope_mode          = RopeMode::Neox;
        d.ffn_act            = FfnActivation::SwiGlu;
        d.use_qk_norm        = true;
        d.qk_norm_after_rope = true;
        handled = true;
        return true;
    }
    if (a == "hunyuan-moe") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::HunyuanMoe;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.use_qk_norm           = true;
        d.qk_norm_after_rope    = true;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Softmax;
        d.moe.norm_weights      = true;
        d.moe.has_shared_expert = true;
        handled = true;
        return true;
    }
    if (a == "dbrx") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::Dbrx;
        d.norm_kind             = NormKind::LayerNorm;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.ffn_use_attn_out_norm = true;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Softmax;
        d.moe.norm_weights      = true;
        handled = true;
        return true;
    }
    if (a == "grok") {
        if (!require_moe()) { return false; }
        d.kind                        = ArchKind::Grok;
        d.rope_mode                   = RopeMode::Neox;
        d.ffn_act                     = FfnActivation::GeGlu;
        d.residual_style              = ResidualStyle::SandwichNorm;
        d.attn_post_use_attn_out_norm = true;
        d.ffn_post_use_layer_out_norm = true;
        d.grok_moe_dense_blend        = true;
        d.moe.enabled                 = true;
        d.moe.gating                  = MoeGatingFunc::Softmax;
        d.moe.norm_weights            = true;
        handled = true;
        return true;
    }
    if (a == "arctic") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::Arctic;
        d.rope_mode             = RopeMode::Normal;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.parallel_moe_from_inp = true;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Softmax;
        d.moe.norm_weights      = true;
        handled = true;
        return true;
    }
    if (a == "bailingmoe") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::BailingMoe;
        d.rope_mode             = RopeMode::Normal;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Softmax;
        d.moe.norm_weights      = false;
        d.moe.has_shared_expert = true;
        handled = true;
        return true;
    }
    if (a == "bailingmoe2") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::BailingMoe2;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.use_qk_norm           = true;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Sigmoid;
        d.moe.norm_weights      = meta.has_expert_weights_norm ? meta.expert_weights_norm : false;
        d.moe.has_shared_expert = true;
        handled = true;
        return true;
    }
    if (a == "mellum") {
        if (!require_moe()) { return false; }
        d.kind             = ArchKind::Mellum;
        d.rope_mode        = RopeMode::Neox;
        d.ffn_act          = FfnActivation::SwiGlu;
        d.use_qk_norm      = true;
        d.moe.enabled      = true;
        d.moe.gating       = MoeGatingFunc::Softmax;
        d.moe.norm_weights = true;
        handled = true;
        return true;
    }
    return false;
}

ArchValidationResult finalize_catalog_moe_hparams(const NativeGgufModel & model, ModelArchDesc & d) {
    const ModelMetadata & meta = model.metadata();
    const std::string & a = meta.architecture;

    // Optional per-layer expert FFN length array (Llama 4, Mellum, etc.).
    if (auto arr = model.kv_i64_array(a + ".expert_feed_forward_length")) {
        if (static_cast<int64_t>(arr->size()) != d.n_layers &&
            static_cast<int64_t>(arr->size()) != meta.block_count) {
            return fail_arch(a + ".expert_feed_forward_length array length mismatch vs block_count");
        }
        d.n_ff_exp_per_layer.assign(arr->begin(), arr->begin() + d.n_layers);
    }

    // Grouped routing metadata validation for non-MLA MoE families (glm4moe, minimax-m2, bailingmoe2).
    if (d.moe.enabled && meta.expert_group_count > 1 && d.kind != ArchKind::DeepSeek2) {
        if (meta.expert_group_used_count <= 0 ||
            meta.expert_group_used_count > meta.expert_group_count ||
            (d.moe.n_expert % meta.expert_group_count) != 0) {
            return fail_arch(a + " invalid grouped MoE routing (experts=" +
                             std::to_string(d.moe.n_expert) + ", groups=" +
                             std::to_string(meta.expert_group_count) + ", group_used=" +
                             std::to_string(meta.expert_group_used_count) + ")");
        }
        d.moe.n_expert_groups = meta.expert_group_count;
        d.moe.n_group_used    = meta.expert_group_used_count;
    }

    if (d.kind == ArchKind::Llama4) {
        if (d.moe_layer_step < 0) {
            return fail_arch("llama4 interleave_moe_layer_step must be >= 0");
        }
        const bool has_swa_kv = model.has_kv(a + ".attention.sliding_window");
        if (has_swa_kv && meta.sliding_window == 0) {
            d.sliding_window = 0;
            d.any_swa_layer = false;
            d.swa_chunked = false;
            d.use_rope_layer.assign(static_cast<size_t>(d.n_layers), 1u);
        } else {
            d.swa_chunked = true;
            d.sliding_window = (meta.sliding_window > 0) ? meta.sliding_window : 8192;
            d.attn_temp_floor_scale = d.sliding_window;
            d.attn_temp_scale = static_cast<float>(model.kv_f64(a + ".attention.temperature_scale").value_or(0.1));
            d.attn_temp_offset = 1.0f;
            d.is_swa_layer.assign(static_cast<size_t>(d.n_layers), 0u);
            d.use_rope_layer.assign(static_cast<size_t>(d.n_layers), 0u);
            d.any_swa_layer = false;
            for (int64_t il = 0; il < d.n_layers; ++il) {
                const bool chunked = !meta.sliding_window_pattern.empty() &&
                                     static_cast<int64_t>(meta.sliding_window_pattern.size()) == d.n_layers
                    ? (meta.sliding_window_pattern[static_cast<size_t>(il)] != 0)
                    : (((il + 1) % 4) != 0);
                d.is_swa_layer[static_cast<size_t>(il)] = chunked ? 1u : 0u;
                d.use_rope_layer[static_cast<size_t>(il)] = (((il + 1) % 4) != 0) ? 1u : 0u;
                if (chunked) { d.any_swa_layer = true; }
            }
            d.rope_freq_base_swa = (meta.rope_freq_base_swa > 0.0f) ? meta.rope_freq_base_swa : d.rope_freq_base;
        }
        if (d.moe.enabled) {
            d.moe.n_ff_shexp = d.moe.n_ff_exp;
            d.moe.has_shared_expert = true;
        }
        return {true, {}};
    }

    if (d.kind == ArchKind::Glm4Moe || d.kind == ArchKind::DeepSeek1 ||
        d.kind == ArchKind::BailingMoe || d.kind == ArchKind::BailingMoe2) {
        const int64_t n_sh = model.kv_i64(a + ".expert_shared_count").value_or(0);
        if (n_sh < 0) {
            return fail_arch(a + " invalid expert_shared_count=" + std::to_string(n_sh));
        }
        d.moe.n_expert_shared = n_sh;
        if (n_sh > 0) {
            const int64_t base_sh = (d.kind == ArchKind::BailingMoe2 && meta.expert_shared_ffn_length > 0)
                ? meta.expert_shared_ffn_length
                : d.moe.n_ff_exp;
            d.moe.n_ff_shexp        = base_sh * n_sh;
            d.moe.has_shared_expert = true;
            d.moe.has_shared_expert_gate = false;
        } else {
            d.moe.n_ff_shexp = 0;
            d.moe.has_shared_expert = false;
        }
        if (d.kind == ArchKind::BailingMoe) {
            d.attn_scale = 1.0f / std::sqrt(static_cast<float>(d.rope_dim));
        }
        return {true, {}};
    }

    if (d.kind == ArchKind::HunyuanMoe) {
        d.moe.n_ff_shexp = (meta.expert_shared_ffn_length > 0) ? meta.expert_shared_ffn_length : d.n_ff;
        d.moe.has_shared_expert = (d.moe.n_ff_shexp > 0);
        return {true, {}};
    }

    if (d.kind == ArchKind::Grok) {
        d.embd_scale = static_cast<float>(model.kv_f64(a + ".embedding_scale").value_or(78.38367176906169));
        d.logit_scale = static_cast<float>(model.kv_f64(a + ".logit_scale").value_or(0.5773502691896257));
        d.attn_logit_softcap = static_cast<float>(model.kv_f64(a + ".attn_logit_softcapping").value_or(30.0));
        d.router_logit_softcap = static_cast<float>(model.kv_f64(a + ".router_logit_softcapping").value_or(30.0));
        d.final_logit_softcap = meta.final_logit_softcap;
        d.attn_scale = 1.0f; // grok.cpp:125 passes kq_scale=1.0f
        return {true, {}};
    }

    if (d.kind == ArchKind::Mellum && d.sliding_window > 0) {
        d.is_swa_layer.assign(static_cast<size_t>(d.n_layers), 0u);
        d.any_swa_layer = false;
        for (int64_t il = 0; il < d.n_layers; ++il) {
            const bool swa = !meta.sliding_window_pattern.empty() &&
                             static_cast<int64_t>(meta.sliding_window_pattern.size()) == d.n_layers
                ? (meta.sliding_window_pattern[static_cast<size_t>(il)] != 0)
                : (((il + 1) % 4) != 0);
            d.is_swa_layer[static_cast<size_t>(il)] = swa ? 1u : 0u;
            if (swa) { d.any_swa_layer = true; }
        }
        return {true, {}};
    }

    if (d.kind == ArchKind::Mistral3 && d.attn_temp_scale != 0.0f) {
        d.attn_temp_offset = 0.0f; // mistral3.cpp:11
        return {true, {}};
    }

    if (d.kind == ArchKind::DeepSeek2) {
        const float ts = static_cast<float>(model.kv_f64(a + ".attention.temperature_scale").value_or(0.0));
        if (ts != 0.0f) {
            const int64_t tlen = model.kv_i64(a + ".attention.temperature_length").value_or(d.rope_scaling.n_ctx_orig);
            if (tlen <= 0) {
                return fail_arch("deepseek2 attention.temperature_scale requires positive temperature_length");
            }
            d.attn_temp_scale = ts;
            d.attn_temp_floor_scale = tlen;
            d.attn_temp_offset = 0.0f;
        }
        return {true, {}};
    }

    return {true, {}};
}

} // namespace zwaan::native::detail
