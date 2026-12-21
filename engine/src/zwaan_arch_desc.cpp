// Zwaan Native Model Architecture Descriptor & Pre-Load Validator (Z4.1).
// Zero llama.cpp dependencies (links against zwaan_native_core + libggml-base only).

#include "zwaan_arch_desc.h"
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
        case ArchKind::Unsupported: return "unsupported";
    }
    return "unsupported";
}

bool is_native_supported_arch(ArchKind kind) {
    return kind != ArchKind::Unsupported;
}

namespace {

ArchValidationResult fail(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

bool is_valid_ggml_weight_type(int32_t type_id) {
    if (type_id < 0 || type_id >= static_cast<int32_t>(GGML_TYPE_COUNT)) {
        return false;
    }
    // Track MXFP4 (39) explicitly as unsupported in Z4.1 until kernel verification lands.
    const auto t = static_cast<ggml_type>(type_id);
    if (t == GGML_TYPE_MXFP4) {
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
            return fail("missing required tensor '" + name + "'");
        }
        return {true, {}};
    }
    if (td->n_dims != 1 || td->ne[0] != expected_ne0) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' shape mismatch: expected [" << expected_ne0
            << "] (1D), got n_dims=" << td->n_dims << " [" << td->ne[0] << ", " << td->ne[1] << "]";
        return fail(oss.str());
    }
    if (must_be_dense_float ? !is_valid_norm_or_bias_type(td->quant.type_id)
                            : !is_valid_ggml_weight_type(td->quant.type_id)) {
        return fail("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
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
            return fail("missing required tensor '" + name + "'");
        }
        return {true, {}};
    }
    if (td->n_dims != 2 || td->ne[0] != expected_ne0 || td->ne[1] != expected_ne1) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' shape mismatch: expected [" << expected_ne0
            << ", " << expected_ne1 << "] (2D), got n_dims=" << td->n_dims
            << " [" << td->ne[0] << ", " << td->ne[1] << "]";
        return fail(oss.str());
    }
    if (!is_valid_ggml_weight_type(td->quant.type_id)) {
        return fail("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    const int64_t blck = ggml_blck_size(static_cast<ggml_type>(td->quant.type_id));
    if (blck <= 0 || (expected_ne0 % blck) != 0) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' ne[0]=" << expected_ne0
            << " is not divisible by dtype '" << td->quant.type_name << "' block size " << blck;
        return fail(oss.str());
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
            return fail("missing required tensor '" + name + "'");
        }
        return {true, {}};
    }
    if (td->n_dims != 3 || td->ne[0] != expected_ne0 ||
        td->ne[1] != expected_ne1 || td->ne[2] != expected_ne2) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' shape mismatch: expected [" << expected_ne0
            << ", " << expected_ne1 << ", " << expected_ne2 << "] (3D), got n_dims="
            << td->n_dims << " [" << td->ne[0] << ", " << td->ne[1] << ", " << td->ne[2] << "]";
        return fail(oss.str());
    }
    if (!is_valid_ggml_weight_type(td->quant.type_id)) {
        return fail("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    const int64_t blck = ggml_blck_size(static_cast<ggml_type>(td->quant.type_id));
    if (blck <= 0 || (expected_ne0 % blck) != 0) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' ne[0]=" << expected_ne0
            << " is not divisible by dtype '" << td->quant.type_name << "' block size " << blck;
        return fail(oss.str());
    }
    out_present = true;
    dtype_counts[td->quant.type_name]++;
    return {true, {}};
}

bool map_arch_profile(const ModelMetadata & meta, ModelArchDesc & d, std::string & err) {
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
    if (a == "mamba" || a == "mamba2" ||
        a == "rwkv6" || a == "rwkv7" || a == "jamba" || a == "falcon-h1" || a == "nemotron-h") {
        err = "unsupported hybrid/recurrent architecture '" + a + "' in Z4.2 (only Qwen DeltaNet hybrids supported)";
        return false;
    }
    if (a == "deepseek2" || a == "deepseek32" || a == "deepseek4" || a == "kimi-linear") {
        err = "unsupported MLA architecture '" + a + "' in Z4.1 (tracked for future MLA latent KV milestone)";
        return false;
    }
    if (a == "openai-moe") {
        err = "unsupported architecture 'openai-moe' in Z4.1 (requires MXFP4 + attention sinks + SwiGLU-OAI milestone)";
        return false;
    }

    err = "unsupported native architecture '" + a +
          "' (Z4.1b native runtime supports: qwen2, llama, qwen3, gemma2, gemma3, gemma4 dense, olmo2, llama_moe, qwen2moe, qwen3moe, olmoe)";
    return false;
}

} // namespace

ArchValidationResult extract_and_validate_arch(
        const NativeGgufModel & model,
        ModelArchDesc &         out_desc) {
    out_desc = ModelArchDesc{};
    const ModelMetadata & meta = model.metadata();

    if (meta.architecture.empty()) {
        return fail("GGUF missing required metadata key 'general.architecture'");
    }
    out_desc.arch_name = meta.architecture;

    // Record unsupported feature descriptors explicitly before dispatch.
    if (meta.kv_lora_rank > 0 || meta.q_lora_rank > 0) {
        out_desc.mla.present      = true;
        out_desc.mla.kv_lora_rank = meta.kv_lora_rank;
        out_desc.mla.q_lora_rank  = meta.q_lora_rank;
    }
    const bool is_qwen_hybrid = (meta.architecture == "qwen35" || meta.architecture == "qwen35moe" ||
                                 meta.architecture == "qwen3next" || meta.architecture == "qwen4exp");
    if (meta.has_recurrent && !is_qwen_hybrid) {
        out_desc.recurrent.kind = RecurrentStateKind::Other;
        return fail(meta.architecture + " model declares recurrent/SSM layers; unsupported outside Qwen DeltaNet hybrids");
    }
    if (out_desc.mla.present) {
        return fail(meta.architecture + " model declares MLA latent attention (kv_lora_rank=" +
                    std::to_string(meta.kv_lora_rank) + "); outside Z4.2 scope");
    }
    if (meta.has_sparse_indexer && meta.architecture != "qwen4exp") {
        return fail(meta.architecture + " model declares sparse attention indexer; only qwen4exp QSA supported in Z4.2");
    }
    if (meta.has_per_layer_embd && meta.architecture != "gemma4" && meta.architecture != "qwen4exp") {
        return fail(meta.architecture + " model declares per-layer embeddings (PLE); outside Z4.2 scope");
    }
    if (meta.shared_kv_layers > 0 && meta.architecture != "gemma4") {
        return fail(meta.architecture + " model declares shared_kv_layers=" +
                    std::to_string(meta.shared_kv_layers) + "; only gemma4 dense supported in Z4.1b");
    }
    if (meta.expert_group_count > 1) {
        return fail(meta.architecture + " model declares grouped MoE routing (expert_group_count=" +
                    std::to_string(meta.expert_group_count) + "); outside Z4.1 scope");
    }

    std::string map_err;
    if (!map_arch_profile(meta, out_desc, map_err)) {
        return fail(map_err);
    }

    const bool is_gemma4_any = (out_desc.kind == ArchKind::Gemma4Dense || out_desc.kind == ArchKind::Gemma4Moe);
    if (!meta.head_count_kv_per_layer.empty() && !is_gemma4_any) {
        for (size_t i = 1; i < meta.head_count_kv_per_layer.size(); ++i) {
            if (meta.head_count_kv_per_layer[i] != meta.head_count_kv_per_layer[0]) {
                return fail("heterogeneous per-layer head_count_kv is unsupported for " + meta.architecture);
            }
        }
    }
    if (meta.key_length_swa > 0 && meta.key_length_swa != meta.key_length && !is_gemma4_any) {
        return fail("heterogeneous SWA head_dim is unsupported for " + meta.architecture + " in Z4.1b");
    }

    // Validate required scalar hyperparameters from GGUF metadata (no hardcoded fallback sizes).
    if (meta.block_count <= 0 || meta.block_count > 512) {
        return fail("invalid or missing " + meta.architecture + ".block_count: " + std::to_string(meta.block_count));
    }
    if (meta.embedding_length <= 0) {
        return fail("invalid or missing " + meta.architecture + ".embedding_length: " + std::to_string(meta.embedding_length));
    }
    if (meta.head_count <= 0) {
        return fail("invalid or missing " + meta.architecture + ".attention.head_count: " + std::to_string(meta.head_count));
    }
    if (meta.head_count_kv <= 0 || meta.head_count_kv > meta.head_count ||
        (meta.head_count % meta.head_count_kv) != 0) {
        return fail("invalid GQA head_count/head_count_kv: " +
                    std::to_string(meta.head_count) + "/" + std::to_string(meta.head_count_kv));
    }
    if (meta.context_length <= 0) {
        return fail("invalid or missing " + meta.architecture + ".context_length: " + std::to_string(meta.context_length));
    }
    if (meta.vocab_size <= 0) {
        return fail("invalid or missing vocabulary size in GGUF metadata");
    }
    if (meta.key_length <= 0 || meta.value_length <= 0 || meta.key_length != meta.value_length) {
        return fail("invalid attention head_dim (key_length=" + std::to_string(meta.key_length) +
                    ", value_length=" + std::to_string(meta.value_length) + ")");
    }
    // Note: Qwen3, Gemma2/3/4 allow head_count * key_length != embedding_length.
    if (meta.feed_forward_length <= 0 && !out_desc.moe.enabled) {
        return fail("invalid or missing " + meta.architecture + ".feed_forward_length");
    }

    const float eps = (out_desc.norm_kind == NormKind::LayerNorm)
        ? meta.layer_norm_eps
        : meta.rms_norm_eps;
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        return fail("invalid or missing normalization epsilon for " + meta.architecture);
    }

    // Validate MoE metadata when enabled.
    if (out_desc.moe.enabled) {
        if (meta.expert_count <= 0 || meta.expert_used_count <= 0 ||
            meta.expert_used_count > meta.expert_count) {
            return fail("invalid MoE expert_count/expert_used_count: " +
                        std::to_string(meta.expert_count) + "/" + std::to_string(meta.expert_used_count));
        }
        // Match upstream llama.cpp: llama_moe and olmoe use n_ff directly when expert_feed_forward_length is unset.
        const int64_t n_ff_exp = meta.expert_ffn_length > 0
            ? meta.expert_ffn_length
            : ((out_desc.kind == ArchKind::LlamaMoe || out_desc.kind == ArchKind::Olmoe)
                   ? meta.feed_forward_length
                   : (meta.feed_forward_length > 0 ? meta.feed_forward_length / meta.expert_used_count : 0));
        if (n_ff_exp <= 0) {
            return fail("cannot determine expert_feed_forward_length for " + meta.architecture);
        }
        out_desc.moe.n_expert      = meta.expert_count;
        out_desc.moe.n_expert_used = meta.expert_used_count;
        out_desc.moe.n_ff_exp      = n_ff_exp;
        out_desc.moe.n_ff_shexp    = meta.expert_shared_ffn_length > 0
            ? meta.expert_shared_ffn_length
            : (out_desc.moe.has_shared_expert ? meta.feed_forward_length : 0);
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
            return fail("unsupported expert_gating_func=" + std::to_string(meta.expert_gating_func));
        }
    }

    const float freq_base = meta.rope_freq_base > 0.0f ? meta.rope_freq_base : 10000.0f;
    const int64_t rope_dim = meta.rope_dim_count > 0 ? meta.rope_dim_count : meta.key_length;
    if (is_hybrid_arch(out_desc.kind)) {
        if (rope_dim <= 0 || rope_dim > meta.key_length || (rope_dim % 2) != 0) {
            return fail("invalid partial RoPE rope_dim=" + std::to_string(rope_dim) +
                        " for head_dim=" + std::to_string(meta.key_length));
        }
    } else if (rope_dim != meta.key_length) {
        return fail("partial RoPE (rope_dim=" + std::to_string(rope_dim) +
                    " != head_dim=" + std::to_string(meta.key_length) + ") is unsupported in Z4.1");
    }

    float rope_freq_scale = 1.0f;
    const std::string scale_key = meta.architecture + ".rope.scaling.type";
    const std::string factor_key = meta.architecture + ".rope.scaling.factor";
    if (auto scale_type = model.kv_string(scale_key)) {
        if (*scale_type == "linear") {
            if (auto factor = model.kv_f64(factor_key)) {
                if (*factor > 0.0) {
                    rope_freq_scale = static_cast<float>(1.0 / *factor);
                }
            }
        } else if (*scale_type != "none" && !scale_type->empty()) {
            return fail("unsupported " + scale_key + " '" + *scale_type + "' in Z4.1");
        }
    }

    out_desc.n_layers           = meta.block_count;
    out_desc.n_embd             = meta.embedding_length;
    out_desc.n_ff               = meta.feed_forward_length;
    out_desc.n_head             = meta.head_count;
    out_desc.n_head_kv          = meta.head_count_kv;
    out_desc.head_dim_k         = meta.key_length;
    out_desc.head_dim_v         = meta.value_length;
    out_desc.n_embd_k_gqa       = meta.head_count_kv * meta.key_length;
    out_desc.n_embd_v_gqa       = meta.head_count_kv * meta.value_length;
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
        return fail("invalid rope_dim_swa=" + std::to_string(out_desc.rope_dim_swa) +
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
    out_desc.is_swa_layer.assign(static_cast<size_t>(out_desc.n_layers), 0u);
    if (out_desc.sliding_window > 0) {
        if (!meta.sliding_window_pattern.empty()) {
            if (static_cast<int64_t>(meta.sliding_window_pattern.size()) != out_desc.n_layers) {
                return fail("sliding_window_pattern length mismatch vs block_count");
            }
            for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                out_desc.is_swa_layer[static_cast<size_t>(il)] = meta.sliding_window_pattern[static_cast<size_t>(il)] != 0 ? 1u : 0u;
                if (out_desc.is_swa_layer[static_cast<size_t>(il)]) { out_desc.any_swa_layer = true; }
            }
        } else if (out_desc.kind == ArchKind::Gemma2Dense) {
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
    out_desc.ple_dim = is_gemma4_any ? meta.embd_length_per_layer : 0;
    if (is_gemma4_any) {
        if (!meta.head_count_kv_per_layer.empty()) {
            if (static_cast<int64_t>(meta.head_count_kv_per_layer.size()) != out_desc.n_layers) {
                return fail("gemma4 attention.head_count_kv length mismatch vs block_count");
            }
            for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                const int64_t hkv = meta.head_count_kv_per_layer[static_cast<size_t>(il)];
                if (hkv <= 0 || hkv > out_desc.n_head || (out_desc.n_head % hkv) != 0) {
                    return fail("gemma4 invalid per-layer head_count_kv=" + std::to_string(hkv) +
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
                return fail("gemma4 requires key_length_swa == value_length_swa");
            }
            for (int64_t il = 0; il < out_desc.n_layers; ++il) {
                if (out_desc.is_swa_layer[static_cast<size_t>(il)]) {
                    out_desc.head_dim_k_per_layer[static_cast<size_t>(il)] = meta.key_length_swa;
                    out_desc.head_dim_v_per_layer[static_cast<size_t>(il)] = hd_vk_swa;
                    out_desc.has_hetero_kv = true;
                }
            }
        }
        out_desc.shared_kv_layers = meta.shared_kv_layers;
        out_desc.n_layer_kv_from_start = out_desc.n_layers - meta.shared_kv_layers;
        if (out_desc.n_layer_kv_from_start < 2) {
            return fail("gemma4 requires block_count - shared_kv_layers >= 2");
        }
        for (int64_t il = out_desc.n_layer_kv_from_start; il < out_desc.n_layers; ++il) {
            const int32_t src =
                static_cast<int32_t>(out_desc.n_layer_kv_from_start - (out_desc.is_swa_layer[static_cast<size_t>(il)] ? 2 : 1));
            if (src < 0 || src >= il || out_desc.kv_source_layer[static_cast<size_t>(src)] >= 0) {
                return fail("gemma4 shared_kv_layers maps layer " + std::to_string(il) +
                            " to invalid KV source layer " + std::to_string(src));
            }
            if (out_desc.is_swa_layer[static_cast<size_t>(src)] != out_desc.is_swa_layer[static_cast<size_t>(il)] ||
                out_desc.head_dim_k_per_layer[static_cast<size_t>(src)] != out_desc.head_dim_k_per_layer[static_cast<size_t>(il)] ||
                out_desc.head_dim_v_per_layer[static_cast<size_t>(src)] != out_desc.head_dim_v_per_layer[static_cast<size_t>(il)]) {
                return fail("gemma4 shared_kv_layers source/target mismatch at layer " + std::to_string(il) +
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

    if (is_hybrid_arch(out_desc.kind)) {
        return detail::validate_hybrid_arch_and_tensors(model, out_desc);
    }

    // Validate global tensors before any allocation.
    bool present = false;
    int32_t dtype_tmp = -1;
    auto r = check_tensor_2d(model, "token_embd.weight", out_desc.n_embd, out_desc.n_vocab,
                             true, present, out_desc.token_embd_dtype, out_desc.tensor_dtype_counts);
    if (!r) { return r; }

    r = check_tensor_1d(model, "output_norm.weight", out_desc.n_embd, true, true,
                        present, out_desc.tensor_dtype_counts);
    if (!r) { return r; }

    bool has_output_w = false;
    r = check_tensor_2d(model, "output.weight", out_desc.n_embd, out_desc.n_vocab,
                        false, has_output_w, out_desc.output_dtype, out_desc.tensor_dtype_counts);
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

    if (is_gemma4_any && model.find_tensor("rope_freqs.weight") != nullptr) {
        r = check_tensor_1d(model, "rope_freqs.weight", out_desc.rope_dim / 2, true, true,
                            present, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
    }

    // Validate every transformer layer's tensors.
    const bool req_pre_norm  = (out_desc.residual_style != ResidualStyle::PostNorm);
    const bool req_post_norm = (out_desc.residual_style != ResidualStyle::PreNorm);

    out_desc.layer_biases.resize(static_cast<size_t>(out_desc.n_layers));
    for (int64_t il = 0; il < out_desc.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bf = out_desc.layer_biases[static_cast<size_t>(il)];
        const int64_t hd_k = out_desc.head_dim_k_at(il);
        const int64_t hd_v = out_desc.head_dim_v_at(il);
        const int64_t hkv_l = out_desc.head_kv_at(il);
        const int64_t q_dim_l = out_desc.n_head * hd_k;
        const int64_t kv_k_l  = hkv_l * hd_k;
        const int64_t kv_v_l  = hkv_l * hd_v;
        const bool has_kv_l   = (out_desc.kv_source_at(il) < 0);
        bf.has_kv = has_kv_l;
        const int64_t q_norm_dim = out_desc.qk_norm_full_width ? q_dim_l : hd_k;
        const int64_t k_norm_dim = (out_desc.kind == ArchKind::Olmoe)
            ? out_desc.n_embd
            : (out_desc.qk_norm_full_width ? kv_k_l : hd_k);

        r = check_tensor_1d(model, p + "attn_norm.weight", out_desc.n_embd, req_pre_norm, true,
                            bf.has_attn_norm, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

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

        r = check_tensor_2d(model, p + "attn_output.weight", q_dim_l, out_desc.n_embd,
                            true, present, dtype_tmp, out_desc.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, p + "attn_output.bias", out_desc.n_embd, false, true,
                            bf.has_o_bias, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        if (out_desc.use_qk_norm) {
            r = check_tensor_1d(model, p + "attn_q_norm.weight", q_norm_dim, true, true,
                                bf.has_q_norm, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            if (has_kv_l) {
                r = check_tensor_1d(model, p + "attn_k_norm.weight", k_norm_dim, true, true,
                                    bf.has_k_norm, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }
        }

        if (is_gemma4_any) {
            if (!out_desc.is_swa_layer[static_cast<size_t>(il)] && model.find_tensor("rope_freqs.weight") != nullptr) {
                bf.has_rope_freqs = true;
            }
            r = check_tensor_1d(model, p + "layer_output_scale.weight", 1, false, true,
                                bf.has_out_scale, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        }

        if (req_post_norm) {
            r = check_tensor_1d(model, p + "post_attention_norm.weight", out_desc.n_embd, true, true,
                                bf.has_attn_post_norm, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        }

        r = check_tensor_1d(model, p + "ffn_norm.weight", out_desc.n_embd, req_pre_norm, true,
                            bf.has_ffn_norm, out_desc.tensor_dtype_counts);
        if (!r) { return r; }

        // Check MoE vs dense FFN per layer (allows mixed leading dense + MoE layers).
        bool has_router = false;
        if (out_desc.moe.enabled) {
            r = check_tensor_2d(model, p + "ffn_gate_inp.weight", out_desc.n_embd, out_desc.moe.n_expert,
                                il >= meta.leading_dense_block_count,
                                has_router, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        } else if (model.find_tensor(p + "ffn_gate_inp.weight") != nullptr) {
            return fail("unexpected MoE router tensor '" + p + "ffn_gate_inp.weight' in dense architecture '" +
                        meta.architecture + "'");
        }

        if (out_desc.moe.enabled && has_router) {
            bf.has_moe = true;
            r = check_tensor_1d(model, p + "ffn_gate_inp.bias", out_desc.moe.n_expert, false, true,
                                bf.has_moe_router_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }

            r = check_tensor_3d(model, p + "ffn_gate_up_exps.weight",
                                out_desc.n_embd, out_desc.moe.n_ff_exp * 2, out_desc.moe.n_expert,
                                false, bf.has_fused_gate_up_exps, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            if (!bf.has_fused_gate_up_exps) {
                r = check_tensor_3d(model, p + "ffn_gate_exps.weight",
                                    out_desc.n_embd, out_desc.moe.n_ff_exp, out_desc.moe.n_expert,
                                    true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_3d(model, p + "ffn_up_exps.weight",
                                    out_desc.n_embd, out_desc.moe.n_ff_exp, out_desc.moe.n_expert,
                                    true, present, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }
            r = check_tensor_3d(model, p + "ffn_down_exps.weight",
                                out_desc.moe.n_ff_exp, out_desc.n_embd, out_desc.moe.n_expert,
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
                r = check_tensor_2d(model, p + "ffn_gate.weight", out_desc.n_embd, out_desc.n_ff,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_up.weight", out_desc.n_embd, out_desc.n_ff,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_down.weight", out_desc.n_ff, out_desc.n_embd,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
            }

            if (out_desc.moe.has_shared_expert && out_desc.moe.n_ff_shexp > 0) {
                r = check_tensor_2d(model, p + "ffn_gate_shexp.weight", out_desc.n_embd, out_desc.moe.n_ff_shexp,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_up_shexp.weight", out_desc.n_embd, out_desc.moe.n_ff_shexp,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "ffn_down_shexp.weight", out_desc.moe.n_ff_shexp, out_desc.n_embd,
                                    true, present, dtype_tmp, out_desc.tensor_dtype_counts);
                if (!r) { return r; }
                bf.has_shared_expert = true;
                if (out_desc.moe.has_shared_expert_gate) {
                    r = check_tensor_1d(model, p + "ffn_gate_inp_shexp.weight", out_desc.n_embd,
                                        true, true, bf.has_shared_expert_gate, out_desc.tensor_dtype_counts);
                    if (!r) { return r; }
                }
            }
        } else {
            r = check_tensor_2d(model, p + "ffn_gate.weight", out_desc.n_embd, out_desc.n_ff,
                                true, present, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "ffn_gate.bias", out_desc.n_ff, false, true,
                                bf.has_ffn_gate_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }

            r = check_tensor_2d(model, p + "ffn_up.weight", out_desc.n_embd, out_desc.n_ff,
                                true, present, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "ffn_up.bias", out_desc.n_ff, false, true,
                                bf.has_ffn_up_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }

            r = check_tensor_2d(model, p + "ffn_down.weight", out_desc.n_ff, out_desc.n_embd,
                                true, present, dtype_tmp, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "ffn_down.bias", out_desc.n_embd, false, true,
                                bf.has_ffn_down_bias, out_desc.tensor_dtype_counts);
            if (!r) { return r; }
        }

        if (req_post_norm) {
            r = check_tensor_1d(model, p + "post_ffw_norm.weight", out_desc.n_embd, true, true,
                                bf.has_ffn_post_norm, out_desc.tensor_dtype_counts);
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

    return {true, {}};
}

} // namespace zwaan::native
