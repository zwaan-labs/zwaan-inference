#pragma once
// Zwaan Native Model Architecture Descriptor & Pre-Load Validator (Z4.1).
//
// Zero llama.cpp dependencies (operates solely on NativeGgufModel + GGML type metadata).
// Extracts composable architectural parameters strictly from GGUF KV metadata and validates
// every required tensor's presence, shape, and dtype before any weight buffer allocation occurs.
// Never hardcodes model sizes or dispatches on filenames / marketing names.

#include "zwaan_gguf_loader.h"
#include "zwaan_state_compat.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace zwaan::native {

enum class ArchKind : uint8_t {
    Unsupported = 0,
    Qwen2Dense  = 1,
    LlamaDense  = 2,
    Qwen3Dense  = 3,
    Gemma2Dense = 4,
    Gemma3Dense = 5,
    Olmo2Dense  = 6,
    LlamaMoe    = 7,
    Qwen2Moe    = 8,
    Qwen3Moe    = 9,
    Olmoe       = 10,
    Gemma4Dense = 11,
};

const char * arch_kind_name(ArchKind kind);
bool is_native_supported_arch(ArchKind kind);

enum class NormKind : uint8_t {
    RmsNorm   = 0,
    LayerNorm = 1,
};

// GGML RoPE type constants (kept backend-independent; matches GGML_ROPE_TYPE_*).
enum class RopeMode : int32_t {
    None   = -1,
    Normal = 0,
    Neox   = 2,
};

enum class FfnActivation : uint8_t {
    SwiGlu     = 0,
    GeGlu      = 1,
    GeGluErf   = 2,
    GeGluQuick = 3,
    ReGlu      = 4,
};

enum class ResidualStyle : uint8_t {
    PreNorm      = 0, // Qwen2, Qwen3, Llama, Qwen2MoE, Qwen3MoE, OLMoE
    PostNorm     = 1, // OLMo2 (post-attn and post-ffn norms only)
    SandwichNorm = 2, // Gemma2, Gemma3 (both pre- and post-norms)
};

enum class MoeGatingFunc : uint8_t {
    Softmax       = 0,
    Sigmoid       = 1,
    SoftmaxWeight = 2,
    SqrtSoftplus  = 3,
};

struct MoeSpec {
    bool          enabled                = false;
    int64_t       n_expert               = 0;
    int64_t       n_expert_used          = 0;
    int64_t       n_ff_exp               = 0;
    int64_t       n_ff_shexp             = 0;
    MoeGatingFunc gating                 = MoeGatingFunc::Softmax;
    bool          norm_weights           = false;
    float         weights_scale          = 1.0f;
    bool          has_shared_expert      = false;
    bool          has_shared_expert_gate = false;
    bool          has_fused_gate_up      = false;
};

// Explicit interface descriptor for MLA architectures (DeepSeek V2/V3/R1, Kimi).
// Parsed for diagnostics and cleanly rejected until latent KV cache support lands.
struct MlaSpec {
    bool    present      = false;
    int64_t kv_lora_rank = 0;
    int64_t q_lora_rank  = 0;
};

struct LayerTensorFlags {
    bool has_q_bias             = false;
    bool has_k_bias             = false;
    bool has_v_bias             = false;
    bool has_o_bias             = false;
    bool has_ffn_gate_bias      = false;
    bool has_ffn_up_bias        = false;
    bool has_ffn_down_bias      = false;
    bool has_q_norm             = false;
    bool has_k_norm             = false;
    bool has_attn_norm          = false;
    bool has_attn_post_norm     = false;
    bool has_ffn_norm           = false;
    bool has_ffn_post_norm      = false;
    bool has_rope_freqs         = false;
    bool has_moe                = false;
    bool has_moe_router_bias    = false;
    bool has_fused_gate_up_exps = false;
    bool has_shared_expert      = false;
    bool has_shared_expert_gate = false;
    bool has_kv                 = true;
    bool has_v_weight           = true;
    bool has_out_scale          = false;
    bool has_ple                = false;
};

using LayerBiasFlags = LayerTensorFlags;

struct ModelArchDesc {
    ArchKind      kind                  = ArchKind::Unsupported;
    std::string   arch_name;            // e.g. "qwen2", "llama", "qwen3", "gemma3", "olmo2"

    // Dimensions extracted strictly from GGUF metadata
    int64_t       n_layers              = 0;
    int64_t       n_embd                = 0;
    int64_t       n_ff                  = 0;
    int64_t       n_head                = 0;
    int64_t       n_head_kv             = 0;
    int64_t       head_dim_k            = 0;
    int64_t       head_dim_v            = 0;
    int64_t       n_embd_k_gqa          = 0; // n_head_kv * head_dim_k
    int64_t       n_embd_v_gqa          = 0; // n_head_kv * head_dim_v
    int64_t       n_vocab               = 0;
    int64_t       n_ctx_train           = 0;

    // Composable architecture traits
    NormKind      norm_kind             = NormKind::RmsNorm;
    RopeMode      rope_mode             = RopeMode::Normal;
    FfnActivation ffn_act               = FfnActivation::SwiGlu;
    ResidualStyle residual_style        = ResidualStyle::PreNorm;
    int64_t       rope_dim              = 0;
    int64_t       rope_dim_swa          = 0;
    float         rope_freq_base        = 10000.0f;
    float         rope_freq_base_swa    = 0.0f;
    float         rope_freq_scale       = 1.0f;
    float         norm_eps              = 1e-6f;
    float         rms_norm_eps          = 1e-6f; // alias kept for Qwen2 callers
    float         embd_scale            = 1.0f;
    float         attn_scale            = 0.0f;  // 0 = 1/sqrt(head_dim_k)
    bool          prescale_q            = false; // true for Gemma2/3: Q *= attn_scale, kq_scale=1.0
    bool          v_unscaled_rms_norm   = false; // true for Gemma4: rms_norm(Vcur, eps)
    float         attn_logit_softcap    = 0.0f;
    float         final_logit_softcap   = 0.0f;
    int64_t       sliding_window        = 0;
    int64_t       shared_kv_layers      = 0;
    int64_t       n_layer_kv_from_start = 0;
    int64_t       ple_dim               = 0;     // Gemma4 per-layer embedding dim (0 = none)
    bool          any_swa_layer         = false;
    bool          has_hetero_kv         = false;
    bool          use_qk_norm           = false;
    bool          qk_norm_full_width    = false; // true for OLMo2/OLMoE ([n_embd] instead of [head_dim])

    // Structural flags inferred from GGUF tensor table (never hardcoded)
    bool          tie_word_embeddings   = false;
    bool          has_output_bias       = false;
    bool          any_qkv_bias          = false;
    bool          any_wo_bias           = false;
    std::vector<uint8_t>          is_swa_layer;
    std::vector<int64_t>          head_dim_k_per_layer;
    std::vector<int64_t>          head_dim_v_per_layer;
    std::vector<int32_t>          kv_source_layer; // -1 = owns KV, >=0 = reuses earlier layer's KV
    std::vector<LayerTensorFlags> layer_biases;    // per-layer tensor presence flags

    int64_t head_dim_k_at(int64_t il) const {
        return (il >= 0 && il < static_cast<int64_t>(head_dim_k_per_layer.size()))
            ? head_dim_k_per_layer[static_cast<size_t>(il)] : head_dim_k;
    }
    int64_t head_dim_v_at(int64_t il) const {
        return (il >= 0 && il < static_cast<int64_t>(head_dim_v_per_layer.size()))
            ? head_dim_v_per_layer[static_cast<size_t>(il)] : head_dim_v;
    }
    int32_t kv_source_at(int64_t il) const {
        return (il >= 0 && il < static_cast<int64_t>(kv_source_layer.size()))
            ? kv_source_layer[static_cast<size_t>(il)] : -1;
    }

    // Composable subsystem specs
    MoeSpec              moe;
    MlaSpec              mla;
    RecurrentStateSchema recurrent;

    // Tokenizer metadata summary (for info/validation)
    int32_t       bos_token_id          = -1;
    int32_t       eos_token_id          = -1;
    int32_t       pad_token_id          = -1;
    bool          add_bos_token         = false;
    std::string   tokenizer_model;      // e.g. "gpt2", "llama", "gemma4"
    std::string   tokenizer_pre;        // e.g. "qwen2"

    // Observed tensor dtype histogram across validated model tensors
    std::map<std::string, uint32_t> tensor_dtype_counts;
    int32_t       token_embd_dtype      = -1;
    int32_t       output_dtype          = -1;
};

struct ArchValidationResult {
    bool        ok = false;
    std::string error;

    explicit operator bool() const { return ok; }
};

// Inspect `model` metadata and validate every required tensor shape & dtype for a
// supported native architecture.
// Returns ok=false with a clear diagnostic on unsupported architecture, missing metadata,
// MLA/recurrent/PLE/MXFP4 features outside Z4.1 scope, or shape/dtype mismatch.
ArchValidationResult extract_and_validate_arch(
    const NativeGgufModel & model,
    ModelArchDesc &         out_desc);

} // namespace zwaan::native
