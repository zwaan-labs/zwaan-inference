// Zwaan Native Dense & Attention-Variant Architecture Catalog (Z10-Final).
// Metadata-driven composable profiles grounded in llama.cpp (1579b02) src/models/*.cpp.
// Zero llama.cpp dependencies (links against zwaan_native_core + libggml-base only).

#include "zwaan_arch_desc.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace zwaan::native::detail {

const char * catalog_arch_kind_name(ArchKind kind) {
    switch (kind) {
        case ArchKind::Llama4:       return "llama4";
        case ArchKind::GemmaDense:   return "gemma_dense";
        case ArchKind::Phi2:         return "phi2";
        case ArchKind::Gpt2:         return "gpt2";
        case ArchKind::GptNeoX:      return "gptneox";
        case ArchKind::OlmoDense:    return "olmo_dense";
        case ArchKind::Granite:      return "granite";
        case ArchKind::ChatGlm:      return "chatglm";
        case ArchKind::Glm4:         return "glm4";
        case ArchKind::Glm4Moe:      return "glm4moe";
        case ArchKind::CommandR:     return "command_r";
        case ArchKind::Cohere2:      return "cohere2";
        case ArchKind::SmolLm3:      return "smollm3";
        case ArchKind::Falcon:       return "falcon";
        case ArchKind::StarCoder:    return "starcoder";
        case ArchKind::StarCoder2:   return "starcoder2";
        case ArchKind::InternLm2:    return "internlm2";
        case ArchKind::Baichuan:     return "baichuan";
        case ArchKind::Mpt:          return "mpt";
        case ArchKind::Bloom:        return "bloom";
        case ArchKind::StableLm:     return "stablelm";
        case ArchKind::Exaone:       return "exaone";
        case ArchKind::Exaone4:      return "exaone4";
        case ArchKind::OpenElm:      return "openelm";
        case ArchKind::Jais:         return "jais";
        case ArchKind::Orion:        return "orion";
        case ArchKind::Xverse:       return "xverse";
        case ArchKind::Plamo:        return "plamo";
        case ArchKind::CodeShell:    return "codeshell";
        case ArchKind::Refact:       return "refact";
        case ArchKind::Mellum:       return "mellum";
        case ArchKind::DeepSeek1:    return "deepseek";
        case ArchKind::MiniMaxM2:    return "minimax_m2";
        case ArchKind::HunyuanDense: return "hunyuan_dense";
        case ArchKind::HunyuanMoe:   return "hunyuan_moe";
        case ArchKind::Dbrx:         return "dbrx";
        case ArchKind::Grok:         return "grok";
        case ArchKind::Arctic:       return "arctic";
        case ArchKind::BailingMoe:   return "bailingmoe";
        case ArchKind::BailingMoe2:  return "bailingmoe2";
        case ArchKind::Nemotron:     return "nemotron";
        case ArchKind::MuseGlimmer:  return "muse-glimmer";
        default:                     return "unsupported";
    }
}

bool allow_catalog_partial_rope(ArchKind kind) {
    return kind == ArchKind::GptNeoX   || kind == ArchKind::StableLm  ||
           kind == ArchKind::Phi2      || kind == ArchKind::Falcon    ||
           kind == ArchKind::MiniMaxM2 || kind == ArchKind::BailingMoe ||
           kind == ArchKind::BailingMoe2 || kind == ArchKind::Nemotron ||
           kind == ArchKind::Glm4      || kind == ArchKind::Glm4Moe   ||
           kind == ArchKind::ChatGlm;
}

bool try_map_catalog_dense_profile(
        const NativeGgufModel & model,
        ModelArchDesc &         d,
        std::string &           err,
        bool &                  handled) {
    handled = false;
    const ModelMetadata & meta = model.metadata();
    const std::string & a = meta.architecture;
    const bool is_moe = (meta.expert_count > 0 || meta.expert_used_count > 0);
    auto reject_moe = [&]() -> bool {
        if (is_moe) {
            err = a + " model declares MoE experts; unsupported in dense " + a + " path";
            handled = true;
            return true;
        }
        return false;
    };

    if (a == "gemma") {
        if (reject_moe()) { return false; }
        d.kind       = ArchKind::GemmaDense;
        d.rope_mode  = RopeMode::Neox;
        d.ffn_act    = FfnActivation::GeGlu;
        d.prescale_q = true;
        handled = true;
        return true;
    }
    if (a == "phi2") {
        if (reject_moe()) { return false; }
        d.kind                    = ArchKind::Phi2;
        d.norm_kind               = NormKind::LayerNorm;
        d.rope_mode               = RopeMode::Neox;
        d.ffn_act                 = FfnActivation::Gelu;
        d.prescale_q              = true;
        d.parallel_residual       = true;
        d.parallel_uses_attn_norm = true;
        d.ffn_norm_optional       = true;
        handled = true;
        return true;
    }
    if (a == "gpt2") {
        if (reject_moe()) { return false; }
        d.kind         = ArchKind::Gpt2;
        d.norm_kind    = NormKind::LayerNorm;
        d.rope_mode    = RopeMode::None;
        d.ffn_act      = FfnActivation::Gelu;
        d.use_pos_embd = true;
        handled = true;
        return true;
    }
    if (a == "gptneox") {
        if (reject_moe()) { return false; }
        d.kind                    = ArchKind::GptNeoX;
        d.norm_kind               = NormKind::LayerNorm;
        d.rope_mode               = RopeMode::Neox;
        d.ffn_act                 = FfnActivation::Gelu;
        d.parallel_residual       = model.kv_bool(a + ".use_parallel_residual").value_or(false);
        handled = true;
        return true;
    }
    if (a == "olmo") {
        if (reject_moe()) { return false; }
        d.kind                 = ArchKind::OlmoDense;
        d.norm_kind            = NormKind::LayerNorm;
        d.rope_mode            = RopeMode::Normal;
        d.ffn_act              = FfnActivation::SwiGlu;
        d.norm_no_weight       = true;
        d.has_output_norm      = false;
        d.output_norm_optional = true;
        d.attn_norm_optional   = true;
        d.ffn_norm_optional    = true;
        handled = true;
        return true;
    }
    if (a == "granite" || a == "granitemoe") {
        d.kind      = ArchKind::Granite;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        if (is_moe) {
            d.moe.enabled           = true;
            d.moe.gating            = MoeGatingFunc::Softmax;
            d.moe.norm_weights      = true;
            d.moe.has_shared_expert = (meta.expert_shared_ffn_length > 0);
        } else if (a == "granitemoe") {
            err = "granitemoe requires expert_count > 0 and expert_used_count > 0";
            handled = true;
            return false;
        }
        handled = true;
        return true;
    }
    if (a == "chatglm") {
        if (reject_moe()) { return false; }
        d.kind                    = ArchKind::ChatGlm;
        d.rope_mode               = RopeMode::Normal;
        d.ffn_act                 = FfnActivation::SwiGlu;
        d.use_fused_ffn_up_always = true;
        handled = true;
        return true;
    }
    if (a == "glm4") {
        if (reject_moe()) { return false; }
        d.kind                    = ArchKind::Glm4;
        d.rope_mode               = RopeMode::Normal;
        d.ffn_act                 = FfnActivation::SwiGlu;
        d.residual_style          = ResidualStyle::SandwichNorm;
        d.use_fused_ffn_up_always = true;
        handled = true;
        return true;
    }
    if (a == "command-r") {
        if (reject_moe()) { return false; }
        d.kind                    = ArchKind::CommandR;
        d.norm_kind               = NormKind::LayerNorm;
        d.rope_mode               = RopeMode::Normal;
        d.ffn_act                 = FfnActivation::SwiGlu;
        d.parallel_residual       = true;
        d.parallel_uses_attn_norm = true;
        d.ffn_norm_optional       = true;
        d.use_qk_norm             = true;
        d.qk_norm_optional        = true;
        d.qk_norm_per_head_2d     = true;
        d.qk_norm_layer_norm      = true;
        handled = true;
        return true;
    }
    if (a == "cohere2") {
        if (reject_moe()) { return false; }
        d.kind                    = ArchKind::Cohere2;
        d.norm_kind               = NormKind::LayerNorm;
        d.rope_mode               = RopeMode::Normal;
        d.ffn_act                 = FfnActivation::SwiGlu;
        d.parallel_residual       = true;
        d.parallel_uses_attn_norm = true;
        d.ffn_norm_optional       = true;
        handled = true;
        return true;
    }
    if (a == "smollm3") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::SmolLm3;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "falcon") {
        if (reject_moe()) { return false; }
        d.kind                    = ArchKind::Falcon;
        d.norm_kind               = NormKind::LayerNorm;
        d.rope_mode               = RopeMode::Neox;
        d.ffn_act                 = FfnActivation::Gelu;
        d.parallel_residual       = true;
        d.parallel_uses_attn_norm = true;
        d.ffn_norm_optional       = true;
        handled = true;
        return true;
    }
    if (a == "starcoder") {
        if (reject_moe()) { return false; }
        d.kind         = ArchKind::StarCoder;
        d.norm_kind    = NormKind::LayerNorm;
        d.rope_mode    = RopeMode::None;
        d.ffn_act      = FfnActivation::Gelu;
        d.use_pos_embd = true;
        handled = true;
        return true;
    }
    if (a == "starcoder2") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::StarCoder2;
        d.norm_kind = NormKind::LayerNorm;
        d.rope_mode = RopeMode::Neox;
        d.ffn_act   = FfnActivation::Gelu;
        handled = true;
        return true;
    }
    if (a == "internlm2") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::InternLm2;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "baichuan") {
        if (reject_moe()) { return false; }
        d.kind = ArchKind::Baichuan;
        const float alibi = static_cast<float>(model.kv_f64(a + ".attention.max_alibi_bias").value_or(0.0));
        d.rope_mode = (meta.block_count == 40 || alibi > 0.0f) ? RopeMode::None : RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "mpt") {
        if (reject_moe()) { return false; }
        d.kind               = ArchKind::Mpt;
        d.norm_kind          = NormKind::LayerNorm;
        d.rope_mode          = RopeMode::None;
        d.ffn_act            = FfnActivation::Gelu;
        d.use_pos_embd       = true;
        d.pos_embd_optional  = true;
        d.use_qk_norm        = true;
        d.qk_norm_optional   = true;
        d.qk_norm_full_width = true;
        d.qk_norm_layer_norm = true;
        handled = true;
        return true;
    }
    if (a == "bloom") {
        if (reject_moe()) { return false; }
        d.kind         = ArchKind::Bloom;
        d.norm_kind    = NormKind::LayerNorm;
        d.rope_mode    = RopeMode::None;
        d.ffn_act      = FfnActivation::Gelu;
        d.has_tok_norm = true;
        handled = true;
        return true;
    }
    if (a == "stablelm") {
        if (reject_moe()) { return false; }
        d.kind                = ArchKind::StableLm;
        d.norm_kind           = NormKind::LayerNorm;
        d.rope_mode           = RopeMode::Neox;
        d.ffn_act             = FfnActivation::SwiGlu;
        d.use_qk_norm         = true;
        d.qk_norm_optional    = true;
        d.qk_norm_per_head_2d = true;
        d.qk_norm_layer_norm  = true;
        d.ffn_norm_optional   = true;
        handled = true;
        return true;
    }
    if (a == "exaone") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::Exaone;
        d.rope_mode = RopeMode::Neox;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "exaone4") {
        if (reject_moe()) { return false; }
        d.kind               = ArchKind::Exaone4;
        d.rope_mode          = RopeMode::Neox;
        d.ffn_act            = FfnActivation::SwiGlu;
        d.residual_style     = ResidualStyle::PostNorm;
        d.use_qk_norm        = true;
        d.attn_norm_optional = true;
        d.ffn_norm_optional  = true;
        handled = true;
        return true;
    }
    if (a == "openelm") {
        if (reject_moe()) { return false; }
        d.kind                  = ArchKind::OpenElm;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.use_qk_norm           = true;
        d.use_attn_qkv_2d_heads = true;
        handled = true;
        return true;
    }
    if (a == "jais") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::Jais;
        d.norm_kind = NormKind::LayerNorm;
        d.rope_mode = RopeMode::None;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "orion") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::Orion;
        d.norm_kind = NormKind::LayerNorm;
        d.rope_mode = RopeMode::Neox;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "xverse") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::Xverse;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "plamo") {
        if (reject_moe()) { return false; }
        d.kind                    = ArchKind::Plamo;
        d.rope_mode               = RopeMode::Neox;
        d.ffn_act                 = FfnActivation::SwiGlu;
        d.parallel_residual       = true;
        d.parallel_uses_attn_norm = true;
        d.ffn_norm_optional       = true;
        handled = true;
        return true;
    }
    if (a == "codeshell") {
        if (reject_moe()) { return false; }
        d.kind                  = ArchKind::CodeShell;
        d.norm_kind             = NormKind::LayerNorm;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::Gelu;
        d.tok_embd_fallback_out = true;
        handled = true;
        return true;
    }
    if (a == "refact") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::Refact;
        d.rope_mode = RopeMode::None;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "nemotron") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::Nemotron;
        d.norm_kind = NormKind::LayerNorm;
        d.rope_mode = RopeMode::Neox;
        d.ffn_act   = FfnActivation::ReluSqr;
        handled = true;
        return true;
    }
    if (a == "muse-glimmer") {
        if (reject_moe()) { return false; }
        d.kind               = ArchKind::MuseGlimmer;
        d.norm_kind          = NormKind::RmsNorm;
        d.rope_mode          = RopeMode::Normal; // llama-model.cpp:3837 (NOT NEOX)
        d.ffn_act            = FfnActivation::SwiGlu;
        d.residual_style     = ResidualStyle::SandwichNorm;
        d.use_qk_norm        = true;
        d.attn_gate_kind     = 2;     // dim-wise sigmoid gate before wo (muse-glimmer.cpp:45,119-125)
        d.tok_norm_no_weight = true;  // weightless embedding RMSNorm (muse-glimmer.cpp:70)
        d.post_norm_eps      = 1e-8f; // distinct post-attn/post-FFN eps (muse-glimmer.cpp:64)
        handled = true;
        return true;
    }
    return false;
}

static void apply_swa_pattern_step(ModelArchDesc & d, int64_t period, const std::vector<int64_t> & explicit_pat) {
    d.is_swa_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    d.any_swa_layer = false;
    if (!explicit_pat.empty() && static_cast<int64_t>(explicit_pat.size()) == d.n_layers) {
        for (int64_t il = 0; il < d.n_layers; ++il) {
            d.is_swa_layer[static_cast<size_t>(il)] = explicit_pat[static_cast<size_t>(il)] != 0 ? 1u : 0u;
            if (d.is_swa_layer[static_cast<size_t>(il)]) { d.any_swa_layer = true; }
        }
        return;
    }
    if (period <= 0) { return; }
    for (int64_t il = 0; il < d.n_layers; ++il) {
        d.is_swa_layer[static_cast<size_t>(il)] = (((il + 1) % period) != 0) ? 1u : 0u;
        if (d.is_swa_layer[static_cast<size_t>(il)]) { d.any_swa_layer = true; }
    }
}

ArchValidationResult finalize_catalog_arch_hparams(const NativeGgufModel & model, ModelArchDesc & d) {
    const ModelMetadata & meta = model.metadata();
    const std::string & a = meta.architecture;

    if (d.kind == ArchKind::GemmaDense) {
        d.embd_scale = std::sqrt(static_cast<float>(d.n_embd));
    } else if (d.kind == ArchKind::Granite) {
        d.embd_scale = static_cast<float>(model.kv_f64(a + ".embedding_scale").value_or(1.0));
        d.residual_scale = static_cast<float>(model.kv_f64(a + ".residual_scale").value_or(1.0));
        const float attn_sc = static_cast<float>(model.kv_f64(a + ".attention.scale").value_or(0.0));
        if (attn_sc > 0.0f) { d.attn_scale = attn_sc; }
        const float ls = static_cast<float>(model.kv_f64(a + ".logit_scale").value_or(1.0));
        if (!(ls > 0.0f) || !std::isfinite(ls)) {
            return fail_arch("granite logit_scale must be finite and > 0");
        }
        d.logit_scale = 1.0f / ls;
        const bool rope_ft = model.kv_bool(a + ".rope.scaling.finetuned").value_or(true);
        if (!rope_ft) { d.use_rope_layer.assign(static_cast<size_t>(d.n_layers), 0u); }
    } else if (d.kind == ArchKind::CommandR || d.kind == ArchKind::Cohere2) {
        d.logit_scale = static_cast<float>(model.kv_f64(a + ".logit_scale").value_or(1.0));
        if (d.kind == ArchKind::Cohere2 && d.sliding_window > 0) {
            apply_swa_pattern_step(d, 4, meta.sliding_window_pattern);
            d.use_rope_layer = d.is_swa_layer; // cohere2.cpp:6 Global layers are NoPE.
            d.rope_freq_base_swa = d.rope_freq_base;
        }
    } else if (d.kind == ArchKind::SmolLm3) {
        d.use_rope_layer.assign(static_cast<size_t>(d.n_layers), 0u);
        for (int64_t il = 0; il < d.n_layers; ++il) {
            d.use_rope_layer[static_cast<size_t>(il)] = (((il + 1) % 4) != 0) ? 1u : 0u;
        }
    } else if (d.kind == ArchKind::Baichuan) {
        const float kv_alibi = static_cast<float>(model.kv_f64(a + ".attention.max_alibi_bias").value_or(0.0));
        d.max_alibi_bias = (kv_alibi > 0.0f) ? kv_alibi : ((d.n_layers == 40) ? 8.0f : 0.0f);
        if (d.max_alibi_bias > 0.0f) { d.rope_mode = RopeMode::None; }
    } else if (d.kind == ArchKind::Mpt) {
        d.max_alibi_bias = static_cast<float>(model.kv_f64(a + ".attention.max_alibi_bias").value_or(0.0));
    } else if (d.kind == ArchKind::Bloom) {
        d.max_alibi_bias = static_cast<float>(model.kv_f64(a + ".attention.max_alibi_bias").value_or(8.0));
    } else if (d.kind == ArchKind::Refact) {
        d.max_alibi_bias = static_cast<float>(model.kv_f64(a + ".attention.max_alibi_bias").value_or(8.0));
    } else if (d.kind == ArchKind::Jais) {
        d.max_alibi_bias = static_cast<float>(model.kv_f64(a + ".attention.max_alibi_bias").value_or(0.0));
        // jais.cpp:83 uses 1.0f / head_dim (not 1/sqrt(head_dim)).
        d.attn_scale = 1.0f / static_cast<float>(d.head_dim_k);
    } else if (d.kind == ArchKind::Exaone4) {
        const int64_t eff_swa = (d.sliding_window > 0) ? d.sliding_window : (d.n_layers == 64 ? 4096 : 0);
        if (eff_swa > 0 && d.n_layers == 64) {
            d.sliding_window = eff_swa;
            apply_swa_pattern_step(d, 4, meta.sliding_window_pattern);
            d.use_rope_layer = d.is_swa_layer;
            d.rope_freq_base_swa = d.rope_freq_base;
        }
    } else if (d.kind == ArchKind::MuseGlimmer) {
        // muse-glimmer.cpp:6-14: logit_scale, optional final_logit_softcap, period-4 SWA,
        // and rope_pattern = is_swa_impl (global layers are NoPE, SWA layers use RoPE).
        d.logit_scale = static_cast<float>(model.kv_f64(a + ".logit_scale").value_or(1.0));
        d.final_logit_softcap = meta.final_logit_softcap;
        if (d.final_logit_softcap < 0.0f || !std::isfinite(d.final_logit_softcap)) {
            return fail_arch("invalid final_logit_softcap for " + a);
        }
        apply_swa_pattern_step(d, 4, meta.sliding_window_pattern);
        d.use_rope_layer = d.is_swa_layer;
        if (d.sliding_window <= 0) {
            d.is_swa_layer.assign(static_cast<size_t>(d.n_layers), 0u);
            d.any_swa_layer = false;
        }
        if (meta.rope_freq_base_swa <= 0.0f) {
            d.rope_freq_base_swa = d.rope_freq_base;
        }
    } else if (d.kind == ArchKind::OpenElm) {
        auto h_arr = model.kv_i64_array(a + ".attention.head_count");
        auto ff_arr = model.kv_i64_array(a + ".feed_forward_length");
        if (h_arr && static_cast<int64_t>(h_arr->size()) == d.n_layers) {
            d.n_head_per_layer = *h_arr;
            for (int64_t il = 0; il < d.n_layers; ++il) {
                const int64_t nh = d.n_head_per_layer[static_cast<size_t>(il)];
                if (nh <= 0) { return fail_arch("openelm invalid per-layer head_count"); }
            }
        } else if (h_arr && !h_arr->empty()) {
            return fail_arch("openelm attention.head_count length mismatch vs block_count");
        }
        if (!meta.head_count_kv_per_layer.empty() &&
            static_cast<int64_t>(meta.head_count_kv_per_layer.size()) == d.n_layers) {
            d.n_head_kv_per_layer = meta.head_count_kv_per_layer;
            for (int64_t il = 0; il < d.n_layers; ++il) {
                const int64_t nh = d.head_at(il);
                const int64_t hkv = d.n_head_kv_per_layer[static_cast<size_t>(il)];
                if (hkv <= 0 || hkv > nh || (nh % hkv) != 0) {
                    return fail_arch("openelm invalid per-layer head_count/head_count_kv at layer " + std::to_string(il));
                }
                if (hkv != d.n_head_kv) { d.has_hetero_kv = true; }
            }
        } else if (!meta.head_count_kv_per_layer.empty()) {
            return fail_arch("openelm attention.head_count_kv length mismatch vs block_count");
        }
        if (ff_arr && static_cast<int64_t>(ff_arr->size()) == d.n_layers) {
            d.n_ff_per_layer = *ff_arr;
        }
    }
    if (d.max_alibi_bias < 0.0f || !std::isfinite(d.max_alibi_bias)) {
        return fail_arch("invalid negative or non-finite max_alibi_bias for " + a);
    }
    if (d.logit_scale == 0.0f || !std::isfinite(d.logit_scale)) {
        return fail_arch("invalid logit_scale for " + a);
    }

    return finalize_catalog_moe_hparams(model, d);
}

} // namespace zwaan::native::detail
