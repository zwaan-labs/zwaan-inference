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
    Qwen35Dense = 12,
    Qwen35Moe   = 13,
    Qwen3Next   = 14,
    Qwen4Exp    = 15,
    Gemma4Moe   = 16,
    Phi3        = 17,
    PhiMoe      = 18,
    Mistral3    = 19,
    OpenAiMoe   = 20,
    DeepSeek2   = 21,
// [Z10F-DENSE-BEGIN]
    Llama4       = 22,
    GemmaDense   = 23,
    Phi2         = 24,
    Gpt2         = 25,
    GptNeoX      = 26,
    OlmoDense    = 27,
    Granite      = 28,
    ChatGlm      = 29,
    Glm4         = 30,
    Glm4Moe      = 31,
    CommandR     = 32,
    Cohere2      = 33,
    SmolLm3      = 34,
    Falcon       = 35,
    StarCoder    = 36,
    StarCoder2   = 37,
    InternLm2    = 38,
    Baichuan     = 39,
    Mpt          = 40,
    Bloom        = 41,
    StableLm     = 42,
    Exaone       = 43,
    Exaone4      = 44,
    OpenElm      = 45,
    Jais         = 46,
    Orion        = 47,
    Xverse       = 48,
    Plamo        = 49,
    CodeShell    = 50,
    Refact       = 51,
    Mellum       = 52,
    DeepSeek1    = 53,
    MiniMaxM2    = 54,
    HunyuanDense = 55,
    HunyuanMoe   = 56,
    Dbrx         = 57,
    Grok         = 58,
    Arctic       = 59,
    BailingMoe   = 60,
    BailingMoe2  = 61,
    Nemotron     = 62,
    MuseGlimmer  = 63,
// [Z10F-DENSE-END]
// [Z10F-HYBRID-BEGIN]
    Mamba         = 64,
    Mamba2        = 65,
    Jamba         = 66,
    FalconH1      = 67,
    NemotronH     = 68,
    NemotronHMoe  = 69,
    GraniteHybrid = 70,
    Lfm2          = 71,
    Lfm2Moe       = 72,
    KimiLinear    = 73,
    Rwkv6         = 74,
    Rwkv6Qwen2    = 75,
    Rwkv7         = 76,
    BitNet        = 77,
    Bert          = 78,
    NomicBert     = 79,
    JinaBertV2    = 80,
    ModernBert    = 81,
    GritLm        = 82,
// [Z10F-HYBRID-END]
// [Z10F-C2-HYBRID-BEGIN]
    Arwkv7        = 83,
    Plamo2        = 84,
// [Z10F-C2-HYBRID-END]
// [Z10F-C2-DENSE-BEGIN]
    Ernie45       = 85,
    Ernie45Moe    = 86,
    SeedOss       = 87,
    Jais2         = 88,
    Arcee         = 89,
    MiniCpm       = 90,
    MiniCpm3      = 91,
    GraniteSwa    = 92,
    Cohere2Moe    = 93,
    ExaoneMoe     = 94,
    SmallThinker  = 95,
    Dots1         = 96,
    Mimo2         = 97,
    Plamo3        = 98,
    Qwen1         = 99,
    Apertus       = 100,
    MainCoder     = 101,
    HyV3          = 102,
    PanguEmbedded = 103,
    Deci          = 104,
    Step35        = 105,
    Afmoe         = 106,
    Nanbeige      = 107,
    GroveMoe      = 108,
// [Z10F-C2-DENSE-END]
// [Z10F-W4-DENSE-BEGIN]
    Mistral4      = 120,
    MobileLlm     = 121,
    GptJ          = 122,
    GraniteSwitch = 123,
    DeepSeek32    = 124,
    DeepSeek4     = 125,
    DeepSeek41    = 126,
    GlmDsa        = 127,
    Glm5Next      = 128,
    BailingMoe3   = 129,
    MiniMaxM3     = 130,
    MistralLarge4 = 131,
    HyV4          = 132,
    HyV4Flash     = 133,
// [Z10F-W4-DENSE-END]
// [Z10F-W4-HYBRID-BEGIN]
    Inkling2      = 150,
    Inkling2Loop  = 151,
    Lfm3          = 152,
    KimiK3        = 153,
    KimiK31       = 154,
    MiniMax01       = 155,
    MiniMaxM1       = 156,
    EuroBert        = 157,
    NeoBert         = 158,
    LlamaEmbed      = 159,
    GemmaEmbedding  = 160,
    GemmaEmbedding2 = 161,
    NomicBertMoe    = 162,
    JinaBertV3      = 163,
    T5Encoder       = 164,
    T5EncDec        = 165,
    Dream           = 166,
    Llada           = 167,
    LladaMoe        = 168,
    Rnd1            = 169,
// [Z10F-W4-HYBRID-END]
// [Z10F-W4-MM-BEGIN]
    MmLlava         = 190,
    MmPixtral       = 191,
    MmQwen2Vl       = 192,
    MmQwen3Vl       = 193,
    MmQwen3VlMoe    = 194,
    MmMiniCpmV      = 195,
    MmInternVl      = 196,
    MmMoondream     = 197,
    MmClipMmproj    = 198,
    MmCogVlm        = 199,
    MmHunyuanVl     = 200,
    MmDeepSeek2Ocr  = 201,
    MmPaddleOcr     = 202,
    MmGemma3n       = 203,
    MmMllama        = 204,
    MmChameleon     = 205,
// [Z10F-W4-MM-END]
// [Z10F-W4-SPEC-BEGIN]
    SpecEagle3          = 220,
    SpecGemma4Assistant = 221,
// [Z10F-W4-SPEC-END]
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
    Imrope = 40,
};

enum class FfnActivation : uint8_t {
    SwiGlu     = 0,
    GeGlu      = 1,
    GeGluErf   = 2,
    GeGluQuick = 3,
    ReGlu      = 4,
    SwiGluOai  = 5,
// [Z10F-DENSE-BEGIN]
    Gelu       = 6, // non-gated: down(gelu(up(x)))
    ReluSqr    = 7, // non-gated: down(relu(up(x))^2)
// [Z10F-DENSE-END]
// [Z10F-C2-DENSE-BEGIN]
    XIelu      = 8, // non-gated: down(ggml_xielu(up(x), alpha_n, alpha_p, beta, eps))
// [Z10F-C2-DENSE-END]
};

enum class RopeScalingType : uint8_t {
    None     = 0,
    Linear   = 1,
    Yarn     = 2,
    LongRope = 3,
};

struct RopeScalingSpec {
    RopeScalingType type                = RopeScalingType::None;
    float           factor              = 1.0f;
    float           freq_scale          = 1.0f;
    float           ext_factor          = 0.0f;
    float           attn_factor         = 1.0f; // pre-adjusted for ggml_rope_ext when ext_factor != 0
    float           beta_fast           = 32.0f;
    float           beta_slow           = 1.0f;
    float           yarn_log_mul        = 0.0f;
    int64_t         n_ctx_orig          = 0;
    bool            has_rope_freqs      = false;
    bool            has_longrope_factors = false;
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
    int64_t       n_expert_groups        = 0;
    int64_t       n_group_used           = 0;
    int64_t       n_expert_shared        = 0;
    bool          has_exp_probs_b        = false;
    bool          has_exp_biases         = false;
// [Z10F-C2-DENSE-BEGIN]
    bool          router_from_inp_l      = false;
    bool          has_fused_shexp_up     = false;
    int64_t       n_group_experts        = 0;
    int64_t       n_ff_chexp             = 0;
    float         expert_group_scale     = 1.0f;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;
// [Z10F-C2-DENSE-END]
};

// Descriptor for DeepSeek V2/V3 Multi-head Latent Attention (MLA).
struct MlaSpec {
    bool    present           = false;
    int64_t kv_lora_rank      = 0;
    int64_t q_lora_rank       = 0;
    int64_t key_length_mla    = 0;
    int64_t value_length_mla  = 0;
    int64_t qk_rope_head_dim  = 0;
    int64_t qk_nope_head_dim  = 0;
    bool    has_split_kv_b    = true;
// [Z10F-C2-DENSE-BEGIN]
    bool    non_absorbed      = false;
// [Z10F-C2-DENSE-END]
};

// Reusable hybrid attention / Gated DeltaNet / HyperConn / QSA / PLE-ngram specs (Z4.2).
struct HybridAttnSpec {
    bool                 enabled              = false;
    bool                 gated_q_proj         = false; // attn_q outputs [q, gate] pairs (2 * n_head * hd)
    bool                 interleaved_ba       = false; // qwen3next interleaved beta/alpha vs flat [beta | alpha]
    int64_t              full_attn_interval   = 4;
    int64_t              ssm_conv_kernel      = 0;
    int64_t              ssm_inner_size       = 0;
    int64_t              ssm_state_size       = 0;
    int64_t              ssm_time_step_rank   = 0; // num_v_heads
    int64_t              ssm_group_count      = 0; // num_k_heads
    std::array<int64_t, 4> rope_sections      = {0, 0, 0, 0};
    std::vector<uint8_t> is_recurrent_layer;
};

struct HyperConnSpec {
    bool    enabled  = false;
    int64_t count    = 0;
    int64_t low_rank = 0;
};

struct SparseIndexerSpec {
    bool                 enabled    = false;
    int64_t              n_head     = 0;
    int64_t              head_size  = 0;
    int64_t              top_k      = 0;
    int64_t              kpool      = 0;
    std::vector<int64_t> compress_ratios;
};

struct PleNgramSpec {
    bool                  enabled         = false;
    int32_t               layer_idx       = -1;
    int64_t               ngram_size      = 0;
    int64_t               heads_per_ngram = 0;
    int64_t               n_heads         = 0;
    int64_t               conv_kernel     = 0;
    int64_t               head_dim        = 0;
    int64_t               eos_token_id    = 0;
    int64_t               image_token_id  = 0;
    std::vector<uint64_t> layer_multipliers;
    std::vector<uint64_t> head_offsets;
    std::vector<uint64_t> head_vocab_sizes;
    std::vector<uint8_t>  is_ple_layer;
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
    bool has_moe_router_scale   = false;
    bool has_down_exps_scale    = false;
    bool has_gemma4_moe_norms   = false;
    bool has_fused_gate_up_exps = false;
    bool has_shared_expert      = false;
    bool has_shared_expert_gate = false;
    bool has_kv                 = true;
    bool has_v_weight           = true;
    bool has_out_scale          = false;
    bool has_ple                = false;
    bool is_recurrent           = false;
    bool has_qsa_indexer        = false;
    bool has_ple_ngram          = false;
    bool has_fused_qkv_gate     = false;
    bool has_ssm_in             = false;
    bool has_ssm_beta_alpha     = false;
    bool has_hc_down_inject     = false;
    bool has_attn_norm_bias     = false;
    bool has_ffn_norm_bias      = false;
    bool has_fused_qkv          = false;
    bool has_fused_ffn_up       = false;
    bool has_attn_sinks         = false;
    bool has_moe_exp_probs_b    = false;
    bool has_moe_gate_exp_bias  = false;
    bool has_moe_up_exp_bias    = false;
    bool has_moe_down_exp_bias  = false;
    bool has_mla_q_a            = false;
    bool has_mla_split_kv_b     = false;
// [Z10F-DENSE-BEGIN]
    bool has_attn_norm_2        = false;
    bool has_attn_norm_2_bias   = false;
    bool has_q_norm_bias        = false;
    bool has_k_norm_bias        = false;
    bool has_ffn_norm_exps      = false;
    bool has_dense_ffn_with_moe = false;
    bool has_attn_out_norm_as_ffn  = false;
    bool has_attn_out_norm_as_post = false;
    bool has_layer_out_norm_as_post = false;
// [Z10F-DENSE-END]
// [Z10F-C2-DENSE-BEGIN]
    bool has_attn_gate          = false;
    bool has_fused_shexp_up     = false;
    bool has_mla_unsplit_kv_b   = false;
    bool has_chexps             = false;
// [Z10F-C2-DENSE-END]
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
    bool          has_output_norm_bias  = false;
    bool          has_attn_post_norm_only = false; // openai-moe: attn_post_norm before MoE, no ffn_norm/post_ffw_norm
    float         attn_temp_scale       = 0.0f;
    int64_t       attn_temp_floor_scale = 0;
// [Z10F-DENSE-BEGIN]
    float         attn_temp_offset      = 0.0f;
    float         residual_scale        = 1.0f;
    float         logit_scale           = 1.0f;
    float         router_logit_softcap  = 0.0f;
    float         max_alibi_bias        = 0.0f;
    int64_t       moe_layer_step        = 0;
    bool          swa_chunked           = false;
    bool          use_pos_embd          = false;
    bool          pos_embd_optional     = false;
    bool          has_pos_embd          = false;
    bool          has_tok_norm          = false;
    bool          tok_norm_no_weight    = false; // weightless embedding RMSNorm (muse-glimmer.cpp:70)
    float         post_norm_eps         = 0.0f;  // 0 = fallback to norm_eps (muse-glimmer.cpp:64 = 1e-8f)
    bool          tok_embd_fallback_out = false;
    bool          norm_no_weight        = false;
    bool          has_output_norm       = true;
    bool          output_norm_optional  = false;
    bool          attn_norm_optional    = false;
    bool          ffn_norm_optional     = false;
    bool          parallel_residual     = false;
    bool          parallel_uses_attn_norm = false;
    bool          parallel_moe_from_inp = false;
    bool          grok_moe_dense_blend  = false;
    bool          qk_norm_no_weight     = false;
    bool          qk_norm_after_rope    = false;
    bool          qk_norm_optional      = false;
    bool          qk_norm_per_head_2d   = false;
    bool          qk_norm_layer_norm    = false;
    bool          use_fused_ffn_up_always = false;
    bool          attn_post_norm_after_res = false;
    bool          ffn_use_attn_out_norm = false;
    bool          attn_post_use_attn_out_norm = false;
    bool          ffn_post_use_layer_out_norm = false;
    bool          use_attn_qkv_2d_heads = false;
    std::vector<uint8_t> use_rope_layer;
    std::vector<int64_t> n_head_per_layer;
    std::vector<int64_t> n_ff_per_layer;
    std::vector<int64_t> n_ff_exp_per_layer;
// [Z10F-DENSE-END]
// [Z10F-C2-DENSE-BEGIN]
    float         attn_value_scale      = 1.0f;
    uint8_t       attn_gate_kind        = 0; // 0=none, 1=head-wise [n_embd, n_head_l], 2=dim-wise [n_embd, n_head_l*hd_k]
    bool          attn_gate_optional    = false;
    bool          use_wo_bias_req       = false;
    bool          ignore_rope_freqs     = false;
    bool          qwen1_half_ff         = false;
    bool          moe_shared_half_blend = false;
    bool          allow_zero_attn_or_ffn = false;
    bool          moe_detect_by_tensor  = false;
    bool          shexp_optional        = false;
    bool          exp_probs_b_required  = false;
    int64_t       n_vocab_out           = 0;
    int64_t       n_phys_layers         = 0;
    int64_t       n_loops               = 1;
    bool          skip_loop_final_norm  = false;
    std::vector<int64_t> rope_dim_per_layer;
    std::vector<float>   xielu_alpha_n;
    std::vector<float>   xielu_alpha_p;
    std::vector<float>   xielu_beta;
    std::vector<float>   xielu_eps;
// [Z10F-C2-DENSE-END]
    RopeScalingSpec rope_scaling;
    bool          any_qkv_bias          = false;
    bool          any_wo_bias           = false;
    std::vector<uint8_t>          is_swa_layer;
    std::vector<int64_t>          head_dim_k_per_layer;
    std::vector<int64_t>          head_dim_v_per_layer;
    std::vector<int64_t>          n_head_kv_per_layer;
    std::vector<int32_t>          kv_source_layer; // -1 = owns KV, >=0 = reuses earlier layer's KV, -2 = no attention KV (recurrent)
    std::vector<LayerTensorFlags> layer_biases;    // per-layer tensor presence flags

    int64_t head_kv_at(int64_t il) const {
        return (il >= 0 && il < static_cast<int64_t>(n_head_kv_per_layer.size()))
            ? n_head_kv_per_layer[static_cast<size_t>(il)] : n_head_kv;
    }
// [Z10F-DENSE-BEGIN]
    int64_t head_at(int64_t il) const {
        return (il >= 0 && il < static_cast<int64_t>(n_head_per_layer.size()))
            ? n_head_per_layer[static_cast<size_t>(il)] : n_head;
    }
    int64_t ff_at(int64_t il) const {
        return (il >= 0 && il < static_cast<int64_t>(n_ff_per_layer.size()))
            ? n_ff_per_layer[static_cast<size_t>(il)] : n_ff;
    }
    int64_t ff_exp_at(int64_t il) const {
        return (il >= 0 && il < static_cast<int64_t>(n_ff_exp_per_layer.size()) &&
                n_ff_exp_per_layer[static_cast<size_t>(il)] > 0)
            ? n_ff_exp_per_layer[static_cast<size_t>(il)] : moe.n_ff_exp;
    }
    bool use_rope_at(int64_t il) const {
        if (rope_mode == RopeMode::None) { return false; }
        if (!use_rope_layer.empty() && il >= 0 && il < static_cast<int64_t>(use_rope_layer.size())) {
            return use_rope_layer[static_cast<size_t>(il)] != 0;
        }
        return true;
    }
// [Z10F-DENSE-END]
// [Z10F-C2-DENSE-BEGIN]
    int64_t rope_dim_at(int64_t il, bool is_swa) const {
        if (!rope_dim_per_layer.empty() && il >= 0 &&
            il < static_cast<int64_t>(rope_dim_per_layer.size()) &&
            rope_dim_per_layer[static_cast<size_t>(il)] > 0) {
            return rope_dim_per_layer[static_cast<size_t>(il)];
        }
        return (is_swa && rope_dim_swa > 0) ? rope_dim_swa : rope_dim;
    }
// [Z10F-C2-DENSE-END]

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
    bool is_recurrent_at(int64_t il) const {
        return hybrid.enabled && il >= 0 &&
               il < static_cast<int64_t>(hybrid.is_recurrent_layer.size()) &&
               hybrid.is_recurrent_layer[static_cast<size_t>(il)] != 0;
    }
    bool is_ple_at(int64_t il) const {
        return ple_ngram.enabled && il >= 0 &&
               il < static_cast<int64_t>(ple_ngram.is_ple_layer.size()) &&
               ple_ngram.is_ple_layer[static_cast<size_t>(il)] != 0;
    }
    bool is_mla_arch() const {
        return (kind == ArchKind::DeepSeek2 || kind == ArchKind::MiniCpm3 ||
                kind == ArchKind::Mistral4) && mla.present;
    }

    // Composable subsystem specs
    MoeSpec              moe;
    MlaSpec              mla;
    RecurrentStateSchema recurrent;
    HybridAttnSpec       hybrid;
    HyperConnSpec        hc;
    SparseIndexerSpec    indexer;
    PleNgramSpec         ple_ngram;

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
ArchValidationResult extract_and_validate_arch(
    const NativeGgufModel & model,
    ModelArchDesc &         out_desc);

namespace detail {
ArchValidationResult fail_arch(const std::string & msg);
bool is_valid_ggml_weight_type(int32_t type_id);
bool is_valid_norm_or_bias_type(int32_t type_id);
ArchValidationResult check_tensor_1d(
    const NativeGgufModel &           model,
    const std::string &               name,
    int64_t                           expected_ne0,
    bool                              required,
    bool                              must_be_dense_float,
    bool &                            out_present,
    std::map<std::string, uint32_t> & dtype_counts);
ArchValidationResult check_tensor_2d(
    const NativeGgufModel &           model,
    const std::string &               name,
    int64_t                           expected_ne0,
    int64_t                           expected_ne1,
    bool                              required,
    bool &                            out_present,
    int32_t &                         out_dtype,
    std::map<std::string, uint32_t> & dtype_counts);
ArchValidationResult check_tensor_3d(
    const NativeGgufModel &           model,
    const std::string &               name,
    int64_t                           expected_ne0,
    int64_t                           expected_ne1,
    int64_t                           expected_ne2,
    bool                              required,
    bool &                            out_present,
    std::map<std::string, uint32_t> & dtype_counts);
ArchValidationResult validate_dense_moe_arch_and_tensors(
    const NativeGgufModel & model,
    ModelArchDesc &         out_desc);
ArchValidationResult validate_mla_arch_and_tensors(
    const NativeGgufModel & model,
    ModelArchDesc &         out_desc);
ArchValidationResult validate_hybrid_arch_and_tensors(
    const NativeGgufModel & model,
    ModelArchDesc &         out_desc);
// [Z10F-DENSE-BEGIN]
const char * catalog_arch_kind_name(ArchKind kind);
bool try_map_catalog_dense_profile(const NativeGgufModel & model, ModelArchDesc & d, std::string & err, bool & handled);
bool try_map_catalog_moe_profile(const NativeGgufModel & model, ModelArchDesc & d, std::string & err, bool & handled);
bool allow_catalog_partial_rope(ArchKind kind);
bool allow_catalog_grouped_moe(const std::string & arch);
bool catalog_moe_uses_n_ff_directly(ArchKind kind);
ArchValidationResult finalize_catalog_arch_hparams(const NativeGgufModel & model, ModelArchDesc & d);
ArchValidationResult finalize_catalog_moe_hparams(const NativeGgufModel & model, ModelArchDesc & d);
// [Z10F-DENSE-END]
// [Z10F-C2-DENSE-BEGIN]
const char * catalog_extra_arch_kind_name(ArchKind kind);
bool try_map_catalog_extra_profile(const NativeGgufModel & model, ModelArchDesc & d, std::string & err, bool & handled);
bool allow_extra_partial_rope(ArchKind kind);
bool extra_moe_uses_n_ff_directly(ArchKind kind);
bool allow_extra_per_layer_heads(ArchKind kind);
bool allow_extra_mla_arch(const std::string & arch);
ArchValidationResult finalize_catalog_extra_hparams(const NativeGgufModel & model, ModelArchDesc & d);
// [Z10F-C2-DENSE-END]
} // namespace detail

inline bool is_mla_arch(ArchKind kind) {
    return kind == ArchKind::DeepSeek2 || kind == ArchKind::MiniCpm3 ||
           kind == ArchKind::Mistral4;
}

inline bool is_hybrid_arch(ArchKind kind) {
    return kind == ArchKind::Qwen35Dense || kind == ArchKind::Qwen35Moe ||
           kind == ArchKind::Qwen3Next   || kind == ArchKind::Qwen4Exp;
}

inline bool resolve_trunk_layers(const ModelMetadata & m, int64_t & out_n_layers, std::string & err_out) {
    if (m.block_count <= 0 || m.block_count > 512) {
        err_out = "invalid or missing " + m.architecture + ".block_count: " + std::to_string(m.block_count);
        return false;
    }
    if (m.nextn_predict_layers < 0 || m.nextn_predict_layers >= m.block_count) {
        err_out = "invalid " + m.architecture + ".nextn_predict_layers: " +
                  std::to_string(m.nextn_predict_layers) + " for block_count=" +
                  std::to_string(m.block_count);
        return false;
    }
    out_n_layers = m.block_count - m.nextn_predict_layers;
    return true;
}

// [Z10F-HYBRID-BEGIN]
const char * hybrid_arch_kind_name(ArchKind kind);

inline bool is_ssm_or_recurrent_primitive_arch(ArchKind kind) {
    return kind == ArchKind::Mamba        || kind == ArchKind::Mamba2       ||
           kind == ArchKind::Jamba        || kind == ArchKind::FalconH1     ||
           kind == ArchKind::NemotronH    || kind == ArchKind::NemotronHMoe ||
           kind == ArchKind::GraniteHybrid|| kind == ArchKind::Lfm2         ||
           kind == ArchKind::Lfm2Moe      || kind == ArchKind::KimiLinear   ||
           kind == ArchKind::Rwkv6        || kind == ArchKind::Rwkv6Qwen2   ||
           kind == ArchKind::Rwkv7;
}

inline bool is_encoder_primitive_arch(ArchKind kind) {
    return kind == ArchKind::Bert       || kind == ArchKind::NomicBert  ||
           kind == ArchKind::JinaBertV2 || kind == ArchKind::ModernBert ||
           kind == ArchKind::GritLm;
}

// Strict metadata & tensor validator for Z10-Final SSM, hybrid, RWKV, BitNet, and
// bidirectional encoder architectures (does NOT enable Qwen2Runner dispatch; runtime
// callers execute these through zwaan_ssm_ops / zwaan_rwkv_ops / zwaan_encoder_ops).
ArchValidationResult validate_ssm_rwkv_bitnet_encoder_arch(
    const NativeGgufModel & model,
    ModelArchDesc &         out_desc);
// [Z10F-HYBRID-END]

} // namespace zwaan::native
