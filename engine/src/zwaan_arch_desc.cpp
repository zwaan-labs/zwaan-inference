// Zwaan Native Model Architecture Descriptor & Pre-Load Validator (Z4.1).
// Zero llama.cpp dependencies (links against zwaan_native_core + libggml-base only).

#include "zwaan_arch_desc.h"
#include "zwaan_hybrid_dispatch.h"
// [Z10F-W4-DENSE-BEGIN]
#include "zwaan_w4_dense.h"
// [Z10F-W4-DENSE-END]
#include "ggml.h"

#include <cmath>
#include <sstream>

namespace zwaan::native {

const char * arch_kind_name(ArchKind kind) {
    switch (kind) {
        case ArchKind::Qwen2Dense:  return "qwen2_dense";
        case ArchKind::LlamaDense:  return "llama_dense";
        case ArchKind::Qwen3Dense:  return "qwen3_dense";
        case ArchKind::Gemma2Dense: return "gemma2_dense";
        case ArchKind::Gemma3Dense: return "gemma3_dense";
        case ArchKind::Olmo2Dense:  return "olmo2_dense";
        case ArchKind::LlamaMoe:    return "llama_moe";
        case ArchKind::Qwen2Moe:    return "qwen2_moe";
        case ArchKind::Qwen3Moe:    return "qwen3_moe";
        case ArchKind::Olmoe:       return "olmoe";
        case ArchKind::Gemma4Dense: return "gemma4_dense";
        case ArchKind::Gemma4Moe:   return "gemma4_moe";
        case ArchKind::Qwen35Dense: return "qwen35_dense";
        case ArchKind::Qwen35Moe:   return "qwen35_moe";
        case ArchKind::Qwen3Next:   return "qwen3next";
        case ArchKind::Qwen4Exp:    return "qwen4exp";
        case ArchKind::Phi3:        return "phi3";
        case ArchKind::PhiMoe:      return "phimoe";
        case ArchKind::Mistral3:    return "mistral3";
        case ArchKind::OpenAiMoe:   return "openai_moe";
        case ArchKind::DeepSeek2:   return "deepseek2";
        case ArchKind::Unsupported: return "unsupported";
// [Z10F-HYBRID-BEGIN]
        default:
            if (const char * hn = hybrid_arch_kind_name(kind)) { return hn; }
// [Z10F-HYBRID-END]
// [Z10F-DENSE-BEGIN]
            if (const char * cn = detail::catalog_arch_kind_name(kind); cn && cn[0] != 'u') { return cn; }
// [Z10F-DENSE-END]
// [Z10F-C2-DENSE-BEGIN]
            if (const char * en = detail::catalog_extra_arch_kind_name(kind); en && en[0] != 'u') { return en; }
// [Z10F-C2-DENSE-END]
// [Z10F-W4-DENSE-BEGIN]
            return w4_dense_arch_kind_name(kind);
// [Z10F-W4-DENSE-END]
    }
    return "unsupported";
}

bool is_native_supported_arch(ArchKind kind) {
// [Z10F-C2-HYBRID-BEGIN]
    if (kind == ArchKind::Unsupported || is_encoder_primitive_arch(kind)) {
        return false;
    }
    return true;
// [Z10F-C2-HYBRID-END]
}

namespace {

static bool map_arch_profile(const NativeGgufModel & model, ModelArchDesc & d, std::string & err) {
    const ModelMetadata & meta = model.metadata();
    const std::string & a = meta.architecture;
    const bool is_moe = (meta.expert_count > 0 || meta.expert_used_count > 0);

    d.norm_kind      = NormKind::RmsNorm;
    d.ffn_act        = FfnActivation::SwiGlu;
    d.residual_style = ResidualStyle::PreNorm;
    d.embd_scale     = 1.0f;
    d.prescale_q     = false;
    d.use_qk_norm    = false;
    d.qk_norm_full_width = false;

    if (a == "qwen2") {
        if (is_moe) {
            err = "qwen2 model declares MoE experts; use architecture 'qwen2moe' instead";
            return false;
        }
        d.kind      = ArchKind::Qwen2Dense;
        d.rope_mode = RopeMode::Neox;
        return true;
    }
    if (a == "qwen2moe") {
        if (!is_moe) {
            err = "qwen2moe requires expert_count > 0 and expert_used_count > 0";
            return false;
        }
        d.kind            = ArchKind::Qwen2Moe;
        d.rope_mode       = RopeMode::Neox;
        d.moe.enabled     = true;
        d.moe.norm_weights = false;
        d.moe.has_shared_expert = true;
        d.moe.has_shared_expert_gate = true;
        return true;
    }
    if (a == "llama") {
        d.kind      = is_moe ? ArchKind::LlamaMoe : ArchKind::LlamaDense;
        d.rope_mode = RopeMode::Normal;
        if (is_moe) {
            d.moe.enabled      = true;
            d.moe.norm_weights = true; // Mixtral / Llama MoE normalizes top-k weights
            d.moe.has_shared_expert = (meta.expert_shared_ffn_length > 0);
        }
        return true;
    }
    if (a == "qwen3") {
        if (is_moe) {
            err = "qwen3 model declares MoE experts; use architecture 'qwen3moe' instead";
            return false;
        }
        d.kind        = ArchKind::Qwen3Dense;
        d.rope_mode   = RopeMode::Neox;
        d.use_qk_norm = true;
        return true;
    }
    if (a == "qwen3moe") {
        if (!is_moe) {
            err = "qwen3moe requires expert_count > 0 and expert_used_count > 0";
            return false;
        }
        d.kind             = ArchKind::Qwen3Moe;
        d.rope_mode        = RopeMode::Neox;
        d.use_qk_norm      = true;
        d.moe.enabled      = true;
        d.moe.norm_weights = true;
        return true;
    }
    if (a == "gemma2" || a == "gemma3") {
        if (is_moe) {
            err = a + " model declares MoE experts; unsupported in dense " + a + " path";
            return false;
        }
        d.kind                = (a == "gemma2") ? ArchKind::Gemma2Dense : ArchKind::Gemma3Dense;
        d.rope_mode           = RopeMode::Neox;
        d.ffn_act             = FfnActivation::GeGlu;
        d.residual_style      = ResidualStyle::SandwichNorm;
        d.use_qk_norm         = (a == "gemma3");
        d.prescale_q          = true;
        d.attn_logit_softcap  = meta.attn_logit_softcap;
        d.final_logit_softcap = meta.final_logit_softcap;
        return true;
    }
    if (a == "olmo2") {
        if (is_moe) {
            err = "olmo2 model declares MoE experts; use architecture 'olmoe' instead";
            return false;
        }
        d.kind               = ArchKind::Olmo2Dense;
        d.rope_mode          = RopeMode::Neox; // confirmed in llama-model.cpp:3904
        d.residual_style     = ResidualStyle::PostNorm;
        d.use_qk_norm        = true;
        d.qk_norm_full_width = true;
        return true;
    }
    if (a == "olmoe") {
        if (!is_moe) {
            err = "olmoe requires expert_count > 0 and expert_used_count > 0";
            return false;
        }
        d.kind               = ArchKind::Olmoe;
        d.rope_mode          = RopeMode::Neox; // confirmed in llama-model.cpp:3905
        d.use_qk_norm        = true;
        d.qk_norm_full_width = true;
        d.moe.enabled        = true;
        d.moe.norm_weights   = false;
        return true;
    }

    if (a == "gemma4") {
        d.kind                = is_moe ? ArchKind::Gemma4Moe : ArchKind::Gemma4Dense;
        d.rope_mode           = RopeMode::Neox;
        d.ffn_act             = FfnActivation::GeGlu;
        d.residual_style      = ResidualStyle::SandwichNorm;
        d.use_qk_norm         = true;
        d.v_unscaled_rms_norm = true;
        d.prescale_q          = false; // gemma4.cpp:18 uses self.scaling = 1.0
        d.final_logit_softcap = meta.final_logit_softcap;
        if (is_moe) {
            d.moe.enabled                = true;
            d.moe.gating                 = MoeGatingFunc::Softmax;
            d.moe.norm_weights           = true;
            d.moe.weights_scale          = 1.0f;
            d.moe.has_shared_expert      = false;
            d.moe.has_shared_expert_gate = false;
        }
        return true;
    }
    if (a == "qwen35") {
        if (is_moe) {
            err = "qwen35 model declares MoE experts; use architecture 'qwen35moe' instead";
            return false;
        }
        d.kind      = ArchKind::Qwen35Dense;
        d.rope_mode = RopeMode::Imrope;
        d.use_qk_norm = true;
        return true;
    }
    if (a == "qwen35moe" || a == "qwen3next") {
        if (!is_moe) {
            err = a + " requires expert_count > 0 and expert_used_count > 0";
            return false;
        }
        d.kind                      = (a == "qwen3next") ? ArchKind::Qwen3Next : ArchKind::Qwen35Moe;
        d.rope_mode                 = (a == "qwen3next") ? RopeMode::Neox : RopeMode::Imrope;
        d.use_qk_norm               = true;
        d.moe.enabled               = true;
        d.moe.norm_weights          = true;
        d.moe.has_shared_expert     = true;
        d.moe.has_shared_expert_gate = true;
        return true;
    }
    if (a == "qwen4exp") {
        if (!is_moe) {
            err = "qwen4exp requires expert_count > 0 and expert_used_count > 0";
            return false;
        }
        d.kind                      = ArchKind::Qwen4Exp;
        d.rope_mode                 = RopeMode::Imrope;
        d.use_qk_norm               = true;
        d.moe.enabled               = true;
        d.moe.norm_weights          = true;
        d.moe.has_shared_expert     = true;
        d.moe.has_shared_expert_gate = true;
        return true;
    }
    if (a == "phi3") {
        d.kind        = ArchKind::Phi3;
        d.rope_mode   = RopeMode::Neox;   // llama-model.cpp:3907
        d.prescale_q  = true;             // phi3.cpp:112
        d.ffn_act     = FfnActivation::SwiGlu;
        if (is_moe) {
            d.moe.enabled      = true;
            d.moe.norm_weights = true;    // phi3.cpp:149
            d.moe.gating       = MoeGatingFunc::Softmax;
        }
        return true;
    }
    if (a == "phimoe") {
        if (!is_moe) {
            err = "phimoe requires expert_count > 0 and expert_used_count > 0";
            return false;
        }
        d.kind             = ArchKind::PhiMoe;
        d.rope_mode        = RopeMode::Neox; // llama-model.cpp:3908
        d.prescale_q       = true;           // models.h:744 reuses phi3::graph
        d.ffn_act          = FfnActivation::SwiGlu;
        d.moe.enabled      = true;
        d.moe.norm_weights = true;
        d.moe.gating       = MoeGatingFunc::Softmax;
        return true;
    }
    if (a == "mistral3") {
        d.kind      = ArchKind::Mistral3;
        d.rope_mode = RopeMode::Normal;   // llama-model.cpp:3854
        if (is_moe) {
            d.moe.enabled           = true;
            d.moe.norm_weights      = true; // mistral3.cpp:246
            d.moe.gating            = MoeGatingFunc::Softmax;
            d.moe.has_shared_expert = (meta.expert_shared_ffn_length > 0);
        }
        return true;
    }
    if (a == "gpt-oss") {
        if (!is_moe) {
            err = "gpt-oss requires expert_count > 0 and expert_used_count > 0";
            return false;
        }
        d.kind                    = ArchKind::OpenAiMoe;
        d.rope_mode               = RopeMode::Neox; // llama-model.cpp:3935
        d.ffn_act                 = FfnActivation::SwiGluOai;
        d.has_attn_post_norm_only = true;           // openai-moe.cpp:113-117
        d.moe.enabled             = true;
        d.moe.gating              = MoeGatingFunc::SoftmaxWeight; // openai-moe.cpp:129
        d.moe.norm_weights        = false;          // openai-moe.cpp:127
        d.moe.has_exp_biases      = true;
        return true;
    }
    if (a == "deepseek2") {
        if (meta.kv_lora_rank <= 0) {
            err = "deepseek2 requires positive attention.kv_lora_rank for MLA";
            return false;
        }
        d.kind                    = ArchKind::DeepSeek2;
        d.rope_mode               = RopeMode::Normal; // llama-model.cpp:3832
        d.ffn_act                 = FfnActivation::SwiGlu;
        if (is_moe) {
            d.moe.enabled           = true;
            d.moe.norm_weights      = meta.has_expert_weights_norm ? meta.expert_weights_norm : false;
            d.moe.gating            = MoeGatingFunc::Softmax;
            d.moe.has_shared_expert = true;
        }
        return true;
    }
// [Z10F-HYBRID-BEGIN]
// [Z10F-C2-HYBRID-BEGIN]
    if (a == "nemotron-h" || a == "kimi-linear" ||
        a == "bert" || a == "nomic-bert" ||
        a == "jina-bert-v2" || a == "modern-bert" || a == "gritlm") {
// [Z10F-C2-HYBRID-END]
        err = "architecture '" + a + "' has Z10F metadata/graph primitives (zwaan_ssm_ops/rwkv/encoder/bitnet) "
              "but NativeWeightModel/Qwen2Runner runtime dispatch is not yet wired (fail-closed)";
        return false;
    }
// [Z10F-HYBRID-END]
    if (a == "kimi-k3" || a == "kimi-k31") {
        err = "unsupported MLA/linear architecture '" + a + "' (only deepseek2 MLA supported)";
        return false;
    }
    if (a == "qwen3.8" || a == "gemma3n" ||
        a == "inkling2" || a == "inkling2-moe") {
        err = "unsupported architecture '" + a + "' in native runtime (fail-closed)";
        return false;
    }
// [Z10F-W4-DENSE-BEGIN]
    {
        bool handled = false;
        if (try_map_w4_dense_profile(model, d, err, handled) || handled) {
            return err.empty();
        }
    }
// [Z10F-W4-DENSE-END]
// [Z10F-DENSE-BEGIN]
    {
        bool handled = false;
        if (detail::try_map_catalog_dense_profile(model, d, err, handled) || handled) {
            return !err.empty() ? false : true;
        }
        if (detail::try_map_catalog_moe_profile(model, d, err, handled) || handled) {
            return !err.empty() ? false : true;
        }
    }
// [Z10F-DENSE-END]
// [Z10F-C2-DENSE-BEGIN]
    {
        bool handled = false;
        if (detail::try_map_catalog_extra_profile(model, d, err, handled) || handled) {
            return !err.empty() ? false : true;
        }
    }
// [Z10F-C2-DENSE-END]

    err = "unsupported native architecture '" + a +
          "' (supports qwen/2/3/35/3next/4exp, llama/llama4, muse-glimmer, gemma/2/3/4, olmo/2, phi2/3/moe, mistral3, gpt2/gptneox/gpt-oss, deepseek/2, granite/moe/swa, chatglm/glm4/moe, command-r/cohere2/moe, smollm3, falcon, starcoder/2, internlm2, baichuan, mpt, bloom, stablelm, exaone/4/moe, openelm, jais/2, orion, xverse, plamo/3, codeshell, refact, nemotron, mellum, minimax-m2, hunyuan-dense/moe, hy_v3, dbrx, grok, arctic, bailingmoe/2, ernie4_5/moe, seed_oss, arcee, minicpm/3, smallthinker, dots1, mimo2, apertus, maincoder, pangu-embedded, deci, step35, afmoe, nanbeige, grovemoe)";
    return false;
}

} // namespace

ArchValidationResult extract_and_validate_arch(
        const NativeGgufModel & model,
        ModelArchDesc &         out_desc) {
    out_desc = ModelArchDesc{};
    const ModelMetadata & meta = model.metadata();
    using detail::fail_arch;

    if (meta.architecture.empty()) {
        return fail_arch("GGUF missing required metadata key 'general.architecture'");
    }
// [Z10F-HYBRID-BEGIN]
    if (is_z10f_wired_hybrid_name(meta.architecture)) {
        ArchValidationResult hres = validate_ssm_rwkv_bitnet_encoder_arch(model, out_desc);
        if (!hres) { return hres; }
        out_desc.bos_token_id    = static_cast<int32_t>(meta.bos_token_id);
        out_desc.eos_token_id    = static_cast<int32_t>(meta.eos_token_id);
        out_desc.pad_token_id    = static_cast<int32_t>(model.kv_i64("tokenizer.ggml.padding_token_id").value_or(-1));
        out_desc.add_bos_token   = model.kv_bool("tokenizer.ggml.add_bos_token").value_or(false);
        out_desc.tokenizer_model = model.kv_string("tokenizer.ggml.model").value_or("");
        out_desc.tokenizer_pre   = model.kv_string("tokenizer.ggml.pre").value_or("");
        return hres;
    }
// [Z10F-HYBRID-END]
    out_desc.arch_name = meta.architecture;

    // Record unsupported feature descriptors explicitly before dispatch.
    if (meta.kv_lora_rank > 0 || meta.q_lora_rank > 0) {
        out_desc.mla.present      = true;
        out_desc.mla.kv_lora_rank = meta.kv_lora_rank;
        out_desc.mla.q_lora_rank  = meta.q_lora_rank;
    }
    const bool is_qwen_hybrid = (meta.architecture == "qwen35" || meta.architecture == "qwen35moe" ||
                                 meta.architecture == "qwen3next" || meta.architecture == "qwen4exp");
// [Z10F-W4-DENSE-BEGIN]
    const bool is_w4_kda = (meta.architecture == "glm5-next" || meta.architecture == "bailingmoe3");
    const bool is_w4_mla = (meta.architecture == "mistral4" || is_z10f_w4_mla_next_name(meta.architecture));
    if (meta.has_recurrent && !is_qwen_hybrid && !is_w4_kda) {
        out_desc.recurrent.kind = RecurrentStateKind::Other;
        return fail_arch(meta.architecture + " model declares recurrent/SSM layers; unsupported outside Qwen DeltaNet hybrids");
    }
    if (out_desc.mla.present && meta.architecture != "deepseek2" &&
        !detail::allow_extra_mla_arch(meta.architecture) && !is_w4_mla) {
        return fail_arch(meta.architecture + " model declares MLA latent attention (kv_lora_rank=" +
                         std::to_string(meta.kv_lora_rank) + "); only deepseek2/minicpm3 MLA supported");
    }
    if (meta.has_sparse_indexer && meta.architecture != "qwen4exp" && !is_z10f_w4_mla_next_name(meta.architecture)) {
        return fail_arch(meta.architecture + " model declares sparse attention indexer; only qwen4exp QSA supported");
    }
    if (meta.has_per_layer_embd && meta.architecture != "gemma4" && meta.architecture != "qwen4exp" &&
        meta.architecture != "deepseek41" && meta.architecture != "hy_v4_flash") {
        return fail_arch(meta.architecture + " model declares per-layer embeddings (PLE); unsupported for this architecture");
    }
// [Z10F-W4-DENSE-END]
    if (meta.shared_kv_layers > 0 && meta.architecture != "gemma4") {
        return fail_arch(meta.architecture + " model declares shared_kv_layers=" +
                         std::to_string(meta.shared_kv_layers) + "; only gemma4 dense supported");
    }
    if (meta.expert_group_count > 1 && !detail::allow_catalog_grouped_moe(meta.architecture) &&
        !is_z10f_w4_mla_next_name(meta.architecture)) {
        return fail_arch(meta.architecture + " model declares grouped MoE routing (expert_group_count=" +
                         std::to_string(meta.expert_group_count) + "); unsupported for this architecture");
    }

    std::string map_err;
    if (!map_arch_profile(model, out_desc, map_err)) {
        return fail_arch(map_err);
    }

    const bool is_gemma4_any = (out_desc.kind == ArchKind::Gemma4Dense || out_desc.kind == ArchKind::Gemma4Moe);
// [Z10F-DENSE-BEGIN]
    const bool is_openelm = (out_desc.kind == ArchKind::OpenElm) ||
                            detail::allow_extra_per_layer_heads(out_desc.kind) ||
                            (out_desc.kind == ArchKind::HyV4Flash) ||
                            (out_desc.kind == ArchKind::Glm5Next) ||
                            (out_desc.kind == ArchKind::BailingMoe3);
// [Z10F-DENSE-END]
    if (!meta.head_count_kv_per_layer.empty() && !is_gemma4_any && !is_openelm) {
        for (size_t i = 1; i < meta.head_count_kv_per_layer.size(); ++i) {
            if (meta.head_count_kv_per_layer[i] != meta.head_count_kv_per_layer[0]) {
                return fail_arch("heterogeneous per-layer head_count_kv is unsupported for " + meta.architecture);
            }
        }
    }
    if (meta.key_length_swa > 0 && meta.key_length_swa != meta.key_length && !is_gemma4_any) {
        return fail_arch("heterogeneous SWA head_dim is unsupported for " + meta.architecture);
    }

    // Validate required scalar hyperparameters from GGUF metadata (no hardcoded fallback sizes).
    {
        int64_t trunk_layers = 0;
        std::string lerr;
        if (!resolve_trunk_layers(meta, trunk_layers, lerr)) { return fail_arch(lerr); }
    }
    if (meta.embedding_length <= 0) {
        return fail_arch("invalid or missing " + meta.architecture + ".embedding_length: " + std::to_string(meta.embedding_length));
    }
// [Z10F-DENSE-BEGIN]
    int64_t eff_head_count = meta.head_count;
    int64_t eff_head_count_kv = meta.head_count_kv;
    int64_t eff_ff_len = meta.feed_forward_length;
    if (eff_ff_len < 0) {
        return fail_arch("invalid negative " + meta.architecture + ".feed_forward_length: " + std::to_string(eff_ff_len));
    }
    if (eff_ff_len == 0) {
        if (auto fa = model.kv_i64_array(meta.architecture + ".feed_forward_length"); fa && !fa->empty()) {
            for (int64_t v : *fa) {
                if (v < 0) {
                    return fail_arch("invalid negative element in " + meta.architecture + ".feed_forward_length: " + std::to_string(v));
                }
                if (v > eff_ff_len) { eff_ff_len = v; }
            }
        }
    }
    if (is_openelm) {
        if (auto ha = model.kv_i64_array(meta.architecture + ".attention.head_count"); ha && !ha->empty()) {
            for (int64_t v : *ha) { if (v > 0) { eff_head_count = v; break; } }
        }
        if (!meta.head_count_kv_per_layer.empty()) {
            for (int64_t v : meta.head_count_kv_per_layer) { if (v > 0) { eff_head_count_kv = v; break; } }
        }
    }
    if (eff_head_count <= 0) {
        return fail_arch("invalid or missing " + meta.architecture + ".attention.head_count: " + std::to_string(eff_head_count));
    }
    if (eff_head_count_kv <= 0 || eff_head_count_kv > eff_head_count ||
        (eff_head_count % eff_head_count_kv) != 0) {
        return fail_arch("invalid GQA head_count/head_count_kv: " +
                         std::to_string(eff_head_count) + "/" + std::to_string(eff_head_count_kv));
    }
// [Z10F-DENSE-END]
    if (meta.context_length <= 0) {
        return fail_arch("invalid or missing " + meta.architecture + ".context_length: " + std::to_string(meta.context_length));
    }
    if (meta.vocab_size <= 0) {
        return fail_arch("invalid or missing vocabulary size in GGUF metadata");
    }
    if (meta.key_length <= 0 || meta.value_length <= 0 ||
        (!out_desc.is_mla_arch() && !is_z10f_w4_mla_next_arch(out_desc.kind) && meta.key_length != meta.value_length)) {
        return fail_arch("invalid attention head_dim (key_length=" + std::to_string(meta.key_length) +
                         ", value_length=" + std::to_string(meta.value_length) + ")");
    }
    // Note: Qwen3, Gemma2/3/4 allow head_count * key_length != embedding_length.
    if (eff_ff_len <= 0 && !out_desc.moe.enabled) {
        return fail_arch("invalid or missing " + meta.architecture + ".feed_forward_length");
    }

    const float eps = (out_desc.norm_kind == NormKind::LayerNorm)
        ? meta.layer_norm_eps
        : meta.rms_norm_eps;
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        return fail_arch("invalid or missing normalization epsilon for " + meta.architecture);
    }

    // Validate MoE metadata when enabled.
    if (out_desc.moe.enabled) {
        if (meta.expert_count <= 0 || meta.expert_used_count <= 0 ||
            meta.expert_used_count > meta.expert_count) {
            return fail_arch("invalid MoE expert_count/expert_used_count: " +
                             std::to_string(meta.expert_count) + "/" + std::to_string(meta.expert_used_count));
        }
        // Match upstream llama.cpp: llama_moe, olmoe, phi3, phimoe, mistral3 use n_ff directly when unset.
        const bool use_n_ff_directly =
            (out_desc.kind == ArchKind::LlamaMoe || out_desc.kind == ArchKind::Olmoe ||
             out_desc.kind == ArchKind::Phi3     || out_desc.kind == ArchKind::PhiMoe ||
             out_desc.kind == ArchKind::Mistral3 ||
             detail::catalog_moe_uses_n_ff_directly(out_desc.kind) ||
             detail::extra_moe_uses_n_ff_directly(out_desc.kind));
        int64_t kv_n_ff_exp = meta.expert_ffn_length;
        if (kv_n_ff_exp <= 0) {
            if (auto arr = model.kv_i64_array(meta.architecture + ".expert_feed_forward_length")) {
                for (int64_t v : *arr) { if (v > 0) { kv_n_ff_exp = v; break; } }
            }
        }
        const int64_t n_ff_exp = kv_n_ff_exp > 0
            ? kv_n_ff_exp
            : (use_n_ff_directly
                   ? eff_ff_len
                   : (eff_ff_len > 0 ? eff_ff_len / meta.expert_used_count : 0));
        if (n_ff_exp <= 0) {
            return fail_arch("cannot determine expert_feed_forward_length for " + meta.architecture);
        }
        out_desc.moe.n_expert      = meta.expert_count;
        out_desc.moe.n_expert_used = meta.expert_used_count;
        out_desc.moe.n_ff_exp      = n_ff_exp;
        out_desc.moe.n_ff_shexp    = meta.expert_shared_ffn_length > 0
            ? meta.expert_shared_ffn_length
            : (out_desc.moe.has_shared_expert ? eff_ff_len : 0);
        if (meta.has_expert_weights_norm) {
            out_desc.moe.norm_weights = meta.expert_weights_norm;
        }
        out_desc.moe.weights_scale = (meta.expert_weights_scale > 0.0f) ? meta.expert_weights_scale : 1.0f;
        // Map GGML/llama.cpp expert_gating_func enum when present (0 = unset/keep arch default).
        if (meta.expert_gating_func == 1)      { out_desc.moe.gating = MoeGatingFunc::Softmax; }
        else if (meta.expert_gating_func == 2) { out_desc.moe.gating = MoeGatingFunc::Sigmoid; }
        else if (meta.expert_gating_func == 3) { out_desc.moe.gating = MoeGatingFunc::SoftmaxWeight; }
        else if (meta.expert_gating_func == 4) { out_desc.moe.gating = MoeGatingFunc::SqrtSoftplus; }
        else if (meta.expert_gating_func != 0) {
            return fail_arch("unsupported expert_gating_func=" + std::to_string(meta.expert_gating_func));
        }
    }

    const float freq_base = meta.rope_freq_base > 0.0f ? meta.rope_freq_base : 10000.0f;
    const int64_t rope_dim = meta.rope_dim_count > 0 ? meta.rope_dim_count : meta.key_length;
    const bool allow_partial_rope =
        is_hybrid_arch(out_desc.kind) || is_mla_arch(out_desc.kind) ||
        out_desc.kind == ArchKind::Phi3 || out_desc.kind == ArchKind::PhiMoe ||
        out_desc.kind == ArchKind::OpenAiMoe || detail::allow_catalog_partial_rope(out_desc.kind) ||
        detail::allow_extra_partial_rope(out_desc.kind) ||
        out_desc.kind == ArchKind::GptJ || is_z10f_w4_mla_next_arch(out_desc.kind);
    if (out_desc.rope_mode != RopeMode::None) {
        if (allow_partial_rope) {
            if (rope_dim <= 0 || rope_dim > meta.key_length || (rope_dim % 2) != 0) {
                return fail_arch("invalid partial RoPE rope_dim=" + std::to_string(rope_dim) +
                                 " for head_dim=" + std::to_string(meta.key_length));
            }
        } else if (rope_dim != meta.key_length) {
            return fail_arch("partial RoPE (rope_dim=" + std::to_string(rope_dim) +
                             " != head_dim=" + std::to_string(meta.key_length) + ") is unsupported for " +
                             meta.architecture);
        }
    }

    // Parse RoPE scaling parameters (none / linear / yarn / longrope) strictly from GGUF KV.
    RopeScalingSpec rs{};
    const std::string kp = meta.architecture + ".rope.scaling.";
    const std::string scale_key = kp + "type";
    const auto scale_type_opt = model.kv_string(scale_key);
    const std::string scale_type = scale_type_opt.value_or("");
    const float raw_factor = static_cast<float>(model.kv_f64(kp + "factor").value_or(0.0));
    const float raw_linear = static_cast<float>(model.kv_f64(meta.architecture + ".rope.scale_linear").value_or(0.0));
    const float eff_factor = raw_factor > 0.0f ? raw_factor : (raw_linear > 0.0f ? raw_linear : 1.0f);
    rs.factor     = eff_factor;
    rs.n_ctx_orig = model.kv_i64(kp + "original_context_length").value_or(meta.context_length);
    if (rs.n_ctx_orig <= 0) { rs.n_ctx_orig = meta.context_length; }
    const float rope_attn_factor = static_cast<float>(model.kv_f64(kp + "attn_factor").value_or(1.0));
    float yarn_log_mul = static_cast<float>(model.kv_f64(kp + "yarn_log_multiplier").value_or(0.0));
    if (out_desc.kind == ArchKind::DeepSeek2 && model.has_kv(kp + "yarn_log_multiplier")) {
        // Match deepseek2.cpp:46-50 [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX].
        yarn_log_mul /= 0.1f;
    }
    rs.yarn_log_mul = yarn_log_mul;
    rs.beta_fast    = static_cast<float>(model.kv_f64(kp + "yarn_beta_fast").value_or(32.0));
    rs.beta_slow    = static_cast<float>(model.kv_f64(kp + "yarn_beta_slow").value_or(1.0));

    if (scale_type.empty() || scale_type == "none") {
        rs.type        = RopeScalingType::None;
        rs.freq_scale  = 1.0f;
        rs.ext_factor  = 0.0f;
        rs.attn_factor = 1.0f;
    } else if (scale_type == "linear") {
        rs.type        = RopeScalingType::Linear;
        rs.freq_scale  = eff_factor > 0.0f ? (1.0f / eff_factor) : 1.0f;
        rs.ext_factor  = 0.0f;
        rs.attn_factor = rope_attn_factor;
    } else if (scale_type == "yarn") {
        if (!(eff_factor > 0.0f)) {
            return fail_arch("yarn rope scaling requires factor > 0");
        }
        rs.type       = RopeScalingType::Yarn;
        rs.freq_scale = 1.0f / eff_factor;
        const float raw_ext = static_cast<float>(model.kv_f64(kp + "yarn_ext_factor").value_or(-1.0));
        rs.ext_factor = (raw_ext >= 0.0f) ? raw_ext : 1.0f;
        const float raw_yaf = static_cast<float>(model.kv_f64(kp + "yarn_attn_factor").value_or(-1.0));
        auto get_mscale = [](float s, float ms) {
            return s <= 1.0f ? 1.0f : (0.1f * ms * std::log(s) + 1.0f);
        };
        float yaf = 1.0f;
        if (rs.ext_factor == 0.0f) {
            yaf = (raw_yaf >= 0.0f) ? raw_yaf : 1.0f;
        } else if (out_desc.kind == ArchKind::DeepSeek2 && yarn_log_mul != 0.0f && yarn_log_mul != 1.0f) {
            // deepseek2.cpp:8-12: mscale == mscale_all_dim cancels to 1.0.
            yaf = 1.0f;
        } else if (yarn_log_mul != 0.0f) {
            yaf = get_mscale(eff_factor, 1.0f) / get_mscale(eff_factor, yarn_log_mul);
        } else {
            yaf = get_mscale(eff_factor, 1.0f);
        }
        // Cancel ggml_rope_ext's internal (1 + 0.1*log(factor)) per llama-context.cpp:328-334.
        if (rs.ext_factor != 0.0f) {
            yaf *= 1.0f / (1.0f + 0.1f * std::log(eff_factor));
        }
        rs.attn_factor = yaf * rope_attn_factor;
    } else if (scale_type == "longrope") {
        rs.type        = RopeScalingType::LongRope;
        rs.freq_scale  = 1.0f;
        rs.ext_factor  = 0.0f;
        rs.attn_factor = rope_attn_factor;
        rs.has_longrope_factors = (model.find_tensor("rope_factors_short.weight") != nullptr ||
                                   model.find_tensor("rope_factors_long.weight") != nullptr);
    } else {
        return fail_arch("unsupported " + scale_key + " '" + scale_type + "' (supported: none, linear, yarn, longrope)");
    }
    const float rope_freq_scale = rs.freq_scale;
    out_desc.rope_scaling = rs;
    if (out_desc.kind == ArchKind::Mistral3) {
        out_desc.attn_temp_scale = static_cast<float>(model.kv_f64(meta.architecture + ".attention.temperature_scale").value_or(0.0));
        if (out_desc.attn_temp_scale != 0.0f) {
            if (rs.n_ctx_orig <= 0) {
                return fail_arch("mistral3 attention.temperature_scale requires positive original_context_length");
            }
            out_desc.attn_temp_floor_scale = rs.n_ctx_orig;
            out_desc.attn_temp_offset = 0.0f;
        }
    }

    out_desc.n_layers           = meta.block_count - meta.nextn_predict_layers;
    out_desc.n_embd             = meta.embedding_length;
    out_desc.n_ff               = eff_ff_len;
    out_desc.n_head             = eff_head_count;
    out_desc.n_head_kv          = eff_head_count_kv;
    out_desc.head_dim_k         = meta.key_length;
    out_desc.head_dim_v         = meta.value_length;
    out_desc.n_embd_k_gqa       = eff_head_count_kv * meta.key_length;
    out_desc.n_embd_v_gqa       = eff_head_count_kv * meta.value_length;
    out_desc.n_vocab            = meta.vocab_size;
    out_desc.n_ctx_train        = meta.context_length;
    out_desc.rope_dim           = rope_dim;
    out_desc.rope_freq_base     = freq_base;
    // Match llama-hparams.h:171 default rope_freq_base_train_swa = 10000.0f for Gemma when omitted.
    const float default_swa_base =
        (out_desc.kind == ArchKind::Gemma2Dense || out_desc.kind == ArchKind::Gemma3Dense ||
         is_gemma4_any)
            ? 10000.0f
            : freq_base;
    out_desc.rope_freq_base_swa = (meta.rope_freq_base_swa > 0.0f) ? meta.rope_freq_base_swa : default_swa_base;
    out_desc.rope_dim_swa = (meta.rope_dim_count_swa > 0) ? meta.rope_dim_count_swa
        : (meta.key_length_swa > 0 ? meta.key_length_swa : rope_dim);
    const int64_t hd_k_swa_eff = (is_gemma4_any && meta.key_length_swa > 0)
        ? meta.key_length_swa
        : out_desc.head_dim_k;
    if (out_desc.rope_dim_swa <= 0 || out_desc.rope_dim_swa > hd_k_swa_eff ||
        (out_desc.rope_dim_swa % 2) != 0) {
        return fail_arch("invalid rope_dim_swa=" + std::to_string(out_desc.rope_dim_swa) +
                         " for swa head_dim=" + std::to_string(hd_k_swa_eff));
    }
    out_desc.rope_freq_scale    = rope_freq_scale;
    out_desc.norm_eps           = eps;
    out_desc.rms_norm_eps       = eps;
    out_desc.sliding_window     = meta.sliding_window;

    if (out_desc.kind == ArchKind::Gemma2Dense || out_desc.kind == ArchKind::Gemma3Dense ||
        is_gemma4_any) {
        out_desc.embd_scale = std::sqrt(static_cast<float>(out_desc.n_embd));
    }
    out_desc.attn_scale = is_gemma4_any
        ? 1.0f
        : (1.0f / std::sqrt(static_cast<float>(out_desc.head_dim_k)));

    // Build per-layer sliding-window pattern.
    // Note: phi3.cpp:15-24 disables SWA in llama.cpp 1579b02 when sliding_window_pattern is absent.
    out_desc.is_swa_layer.assign(static_cast<size_t>(out_desc.n_layers), 0u);
    if (out_desc.sliding_window > 0 &&
        !(out_desc.kind == ArchKind::Phi3 && meta.sliding_window_pattern.empty())) {
        if (!meta.sliding_window_pattern.empty()) {
            if (static_cast<int64_t>(meta.sliding_window_pattern.size()) != out_desc.n_layers &&
                static_cast<int64_t>(meta.sliding_window_pattern.size()) != meta.block_count) {
                return fail_arch("sliding_window_pattern length mismatch vs block_count");
            }
            for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                out_desc.is_swa_layer[static_cast<size_t>(il)] = meta.sliding_window_pattern[static_cast<size_t>(il)] != 0 ? 1u : 0u;
                if (out_desc.is_swa_layer[static_cast<size_t>(il)]) { out_desc.any_swa_layer = true; }
            }
        } else if (out_desc.kind == ArchKind::Gemma2Dense || out_desc.kind == ArchKind::OpenAiMoe) {
            for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                out_desc.is_swa_layer[static_cast<size_t>(il)] = (il % 2 == 0) ? 1u : 0u;
            }
            out_desc.any_swa_layer = (out_desc.n_layers > 0);
        } else if (out_desc.kind == ArchKind::Gemma3Dense || out_desc.kind == ArchKind::Gemma4Dense || out_desc.kind == ArchKind::Gemma4Moe) {
            for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                out_desc.is_swa_layer[static_cast<size_t>(il)] = (((il + 1) % 6) != 0) ? 1u : 0u;
            }
            out_desc.any_swa_layer = (out_desc.n_layers > 0);
        } else {
            std::fill(out_desc.is_swa_layer.begin(), out_desc.is_swa_layer.end(), uint8_t{1});
            out_desc.any_swa_layer = true;
        }
    }

    // Per-layer heterogeneous KV geometry & layer sharing (Gemma 4 dense & MoE).
    out_desc.head_dim_k_per_layer.assign(static_cast<size_t>(out_desc.n_layers), out_desc.head_dim_k);
    out_desc.head_dim_v_per_layer.assign(static_cast<size_t>(out_desc.n_layers), out_desc.head_dim_v);
    out_desc.n_head_kv_per_layer.assign(static_cast<size_t>(out_desc.n_layers), out_desc.n_head_kv);
    out_desc.kv_source_layer.assign(static_cast<size_t>(out_desc.n_layers), -1);
// [Z10F-DENSE-BEGIN]
    if (auto cat_r = detail::finalize_catalog_arch_hparams(model, out_desc); !cat_r) {
        return cat_r;
    }
// [Z10F-DENSE-END]
// [Z10F-C2-DENSE-BEGIN]
    if (auto cat_r2 = detail::finalize_catalog_extra_hparams(model, out_desc); !cat_r2) {
        return cat_r2;
    }
// [Z10F-C2-DENSE-END]
// [Z10F-W4-DENSE-BEGIN]
    if (auto w4_r = finalize_w4_dense_hparams(model, out_desc); !w4_r) {
        return w4_r;
    }
// [Z10F-W4-DENSE-END]
    if (out_desc.n_ff_per_layer.empty()) {
        if (auto fa = model.kv_i64_array(meta.architecture + ".feed_forward_length")) {
            for (size_t i = 0; i < fa->size(); ++i) {
                if ((*fa)[i] < 0) {
                    return fail_arch(meta.architecture + " invalid negative feed_forward_length at index " + std::to_string(i));
                }
            }
            const int64_t fa_n = static_cast<int64_t>(fa->size());
            if (fa_n == out_desc.n_layers ||
                (out_desc.n_loops == 1 && meta.block_count >= out_desc.n_layers && fa_n == meta.block_count)) {
                out_desc.n_ff_per_layer.assign(fa->begin(), fa->begin() + out_desc.n_layers);
            } else if (out_desc.n_loops > 1 && out_desc.n_phys_layers > 0 &&
                       (fa_n == out_desc.n_phys_layers ||
                        (meta.block_count >= out_desc.n_phys_layers && fa_n == meta.block_count))) {
                out_desc.n_ff_per_layer.resize(static_cast<size_t>(out_desc.n_layers));
                for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                    out_desc.n_ff_per_layer[static_cast<size_t>(il)] = (*fa)[static_cast<size_t>(il % out_desc.n_phys_layers)];
                }
            } else {
                return fail_arch(meta.architecture + ".feed_forward_length array length mismatch vs block_count");
            }
            for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                const int64_t nff = out_desc.n_ff_per_layer[static_cast<size_t>(il)];
                if (nff < 0 || (!out_desc.allow_zero_attn_or_ffn && nff == 0 && !out_desc.moe.enabled)) {
                    return fail_arch(meta.architecture + " invalid per-layer feed_forward_length at layer " + std::to_string(il));
                }
            }
        }
    }
    out_desc.ple_dim = is_gemma4_any ? meta.embd_length_per_layer : 0;
    if (is_gemma4_any) {
        if (!meta.head_count_kv_per_layer.empty()) {
            const int64_t hkv_n = static_cast<int64_t>(meta.head_count_kv_per_layer.size());
            if (hkv_n != out_desc.n_layers &&
                !(meta.block_count >= out_desc.n_layers && hkv_n == meta.block_count)) {
                return fail_arch("gemma4 attention.head_count_kv length mismatch vs block_count");
            }
            for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                const int64_t hkv = meta.head_count_kv_per_layer[static_cast<size_t>(il)];
                if (hkv <= 0 || hkv > out_desc.n_head || (out_desc.n_head % hkv) != 0) {
                    return fail_arch("gemma4 invalid per-layer head_count_kv=" + std::to_string(hkv) +
                                     " at layer " + std::to_string(il));
                }
                out_desc.n_head_kv_per_layer[static_cast<size_t>(il)] = hkv;
                if (hkv != out_desc.n_head_kv) {
                    out_desc.has_hetero_kv = true;
                }
            }
        }
        if (meta.key_length_swa > 0 && meta.key_length_swa != meta.key_length) {
            const int64_t hd_vk_swa = meta.value_length_swa > 0 ? meta.value_length_swa : meta.key_length_swa;
            if (hd_vk_swa != meta.key_length_swa) {
                return fail_arch("gemma4 requires key_length_swa == value_length_swa");
            }
            for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                if (out_desc.is_swa_layer[static_cast<size_t>(il)]) {
                    out_desc.head_dim_k_per_layer[static_cast<size_t>(il)] = meta.key_length_swa;
                    out_desc.head_dim_v_per_layer[static_cast<size_t>(il)] = hd_vk_swa;
                    out_desc.has_hetero_kv = true;
                }
            }
        }
        if (meta.shared_kv_layers < 0 || meta.shared_kv_layers > out_desc.n_layers - 2) {
            return fail_arch("gemma4 invalid shared_kv_layers=" + std::to_string(meta.shared_kv_layers) +
                             " for n_layers=" + std::to_string(out_desc.n_layers));
        }
        out_desc.shared_kv_layers = meta.shared_kv_layers;
        out_desc.n_layer_kv_from_start = out_desc.n_layers - meta.shared_kv_layers;
        if (out_desc.n_layer_kv_from_start < 2) {
            return fail_arch("gemma4 requires n_layers - shared_kv_layers >= 2");
        }
        for (int64_t il = out_desc.n_layer_kv_from_start; il < out_desc.n_layers; ++il) {
            int32_t src = -1;
            const uint8_t want_swa = out_desc.is_swa_layer[static_cast<size_t>(il)];
            for (int64_t cand = out_desc.n_layer_kv_from_start - 1; cand >= 0; --cand) {
                if (out_desc.is_swa_layer[static_cast<size_t>(cand)] == want_swa &&
                    out_desc.kv_source_layer[static_cast<size_t>(cand)] < 0) {
                    src = static_cast<int32_t>(cand);
                    break;
                }
            }
            if (src < 0 || src >= il) {
                return fail_arch("gemma4 shared_kv_layers maps layer " + std::to_string(il) +
                                 " to invalid KV source layer " + std::to_string(src));
            }
            if (out_desc.n_head_kv_per_layer[static_cast<size_t>(src)] != out_desc.n_head_kv_per_layer[static_cast<size_t>(il)] ||
                out_desc.head_dim_k_per_layer[static_cast<size_t>(src)] != out_desc.head_dim_k_per_layer[static_cast<size_t>(il)] ||
                out_desc.head_dim_v_per_layer[static_cast<size_t>(src)] != out_desc.head_dim_v_per_layer[static_cast<size_t>(il)]) {
                return fail_arch("gemma4 shared_kv_layers source/target mismatch at layer " + std::to_string(il) +
                                 " -> " + std::to_string(src));
            }
            out_desc.kv_source_layer[static_cast<size_t>(il)] = src;
            out_desc.has_hetero_kv = true;
        }
    }

    out_desc.bos_token_id    = static_cast<int32_t>(meta.bos_token_id);
    out_desc.eos_token_id    = static_cast<int32_t>(meta.eos_token_id);
    out_desc.pad_token_id    = static_cast<int32_t>(model.kv_i64("tokenizer.ggml.padding_token_id").value_or(-1));
    out_desc.add_bos_token   = model.kv_bool("tokenizer.ggml.add_bos_token").value_or(false);
    out_desc.tokenizer_model = model.kv_string("tokenizer.ggml.model").value_or("");
    out_desc.tokenizer_pre   = model.kv_string("tokenizer.ggml.pre").value_or("");

// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_custom_arch(out_desc.kind)) {
        return validate_w4_dense_arch(model, out_desc);
    }
// [Z10F-W4-DENSE-END]
    if (is_hybrid_arch(out_desc.kind)) {
        return detail::validate_hybrid_arch_and_tensors(model, out_desc);
    }
    if (is_mla_arch(out_desc.kind)) {
        return detail::validate_mla_arch_and_tensors(model, out_desc);
    }

    return detail::validate_dense_moe_arch_and_tensors(model, out_desc);
}

} // namespace zwaan::native
