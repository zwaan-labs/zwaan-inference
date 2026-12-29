// Zwaan Native Wave-2 Dense, Attention-Variant, MoE & MLA Architecture Catalog (Z10-Final).
// Metadata-driven composable profiles grounded in llama.cpp (1579b02) src/models/*.cpp.
// Zero llama.cpp dependencies (links against zwaan_native_core + libggml-base only).

#include "zwaan_arch_desc.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native::detail {

namespace {

static bool read_f32_scalar_or_arr(
        const NativeGgufModel & model,
        const std::string &     key,
        int64_t                 n_layers,
        bool                    required,
        std::vector<float> &    out,
        std::string &           err) {
    out.clear();
    if (!model.has_kv(key)) {
        if (required) {
            err = "missing required metadata key '" + key + "'";
            return false;
        }
        return true;
    }
    if (auto s = model.kv_f64(key)) {
        const float v = static_cast<float>(*s);
        if (!std::isfinite(v)) {
            err = "non-finite scalar value in '" + key + "'";
            return false;
        }
        out.assign(static_cast<size_t>(n_layers), v);
        return true;
    }
    if (model.shards().empty()) {
        err = "cannot read float array '" + key + "' without shard path";
        return false;
    }
    gguf_init_params gp{true, nullptr};
    gguf_context * gctx = gguf_init_from_file(model.shards()[0].path.c_str(), gp);
    if (!gctx) {
        err = "failed reopening GGUF header for float array '" + key + "'";
        return false;
    }
    const int64_t kid = gguf_find_key(gctx, key.c_str());
    bool ok = false;
    if (kid >= 0 && gguf_get_kv_type(gctx, kid) == GGUF_TYPE_ARRAY) {
        const gguf_type at = gguf_get_arr_type(gctx, kid);
        const size_t n = gguf_get_arr_n(gctx, kid);
        if (static_cast<int64_t>(n) != n_layers) {
            err = key + " array length mismatch vs block_count";
        } else if (at == GGUF_TYPE_FLOAT32 || at == GGUF_TYPE_FLOAT64) {
            const void * data = gguf_get_arr_data(gctx, kid);
            out.resize(static_cast<size_t>(n_layers));
            ok = true;
            for (int64_t i = 0; i < n_layers; ++i) {
                const float v = (at == GGUF_TYPE_FLOAT32)
                    ? static_cast<const float *>(data)[i]
                    : static_cast<float>(static_cast<const double *>(data)[i]);
                if (!std::isfinite(v)) {
                    err = "non-finite value in '" + key + "'";
                    ok = false;
                    break;
                }
                out[static_cast<size_t>(i)] = v;
            }
        } else {
            err = "metadata key '" + key + "' array element type must be float32 or float64";
        }
    } else {
        err = "metadata key '" + key + "' must be float or float array";
    }
    gguf_free(gctx);
    return ok;
}

static void apply_extra_swa_pattern(
        ModelArchDesc &              d,
        int64_t                      period,
        bool                         invert_global_zero,
        const std::vector<int64_t> & explicit_pat) {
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
        const bool is_swa = invert_global_zero
            ? ((il % period) != 0)
            : (((il + 1) % period) != 0);
        d.is_swa_layer[static_cast<size_t>(il)] = is_swa ? 1u : 0u;
        if (is_swa) { d.any_swa_layer = true; }
    }
}

static ArchValidationResult load_per_layer_head_ff_arrays(
        const NativeGgufModel & model,
        const std::string &     a,
        ModelArchDesc &         d,
        bool                    allow_zero) {
    if (auto ha = model.kv_i64_array(a + ".attention.head_count")) {
        if (static_cast<int64_t>(ha->size()) != d.n_layers) {
            return fail_arch(a + ".attention.head_count array length mismatch vs block_count");
        }
        d.n_head_per_layer = *ha;
    }
    if (auto hka = model.kv_i64_array(a + ".attention.head_count_kv")) {
        if (static_cast<int64_t>(hka->size()) != d.n_layers) {
            return fail_arch(a + ".attention.head_count_kv array length mismatch vs block_count");
        }
        d.n_head_kv_per_layer = *hka;
    }
    if (auto fa = model.kv_i64_array(a + ".feed_forward_length")) {
        if (static_cast<int64_t>(fa->size()) != d.n_layers) {
            return fail_arch(a + ".feed_forward_length array length mismatch vs block_count");
        }
        d.n_ff_per_layer = *fa;
    }
    for (int64_t il = 0; il < d.n_layers; ++il) {
        const int64_t nh  = d.head_at(il);
        const int64_t hkv = d.head_kv_at(il);
        const int64_t nff = d.ff_at(il);
        if (nh < 0 || (!allow_zero && nh == 0)) {
            return fail_arch(a + " invalid per-layer head_count at layer " + std::to_string(il));
        }
        if (hkv < 0 || (!allow_zero && hkv == 0)) {
            return fail_arch(a + " invalid per-layer head_count_kv at layer " + std::to_string(il));
        }
        if (nh > 0 && hkv > 0 && (hkv > nh || (nh % hkv) != 0)) {
            return fail_arch(a + " invalid per-layer GQA ratio at layer " + std::to_string(il));
        }
        if (nff < 0 || (!allow_zero && nff == 0 && !d.moe.enabled)) {
            return fail_arch(a + " invalid per-layer feed_forward_length at layer " + std::to_string(il));
        }
        if (hkv != d.n_head_kv) {
            d.has_hetero_kv = true;
        }
    }
    return {true, {}};
}

} // namespace

const char * catalog_extra_arch_kind_name(ArchKind kind) {
    switch (kind) {
        case ArchKind::Ernie45:       return "ernie4_5";
        case ArchKind::Ernie45Moe:    return "ernie4_5_moe";
        case ArchKind::SeedOss:       return "seed_oss";
        case ArchKind::Jais2:         return "jais2";
        case ArchKind::Arcee:         return "arcee";
        case ArchKind::MiniCpm:       return "minicpm";
        case ArchKind::MiniCpm3:      return "minicpm3";
        case ArchKind::GraniteSwa:    return "granite_swa";
        case ArchKind::Cohere2Moe:    return "cohere2moe";
        case ArchKind::ExaoneMoe:     return "exaone_moe";
        case ArchKind::SmallThinker:  return "smallthinker";
        case ArchKind::Dots1:         return "dots1";
        case ArchKind::Mimo2:         return "mimo2";
        case ArchKind::Plamo3:        return "plamo3";
        case ArchKind::Qwen1:         return "qwen";
        case ArchKind::Apertus:       return "apertus";
        case ArchKind::MainCoder:     return "maincoder";
        case ArchKind::HyV3:          return "hy_v3";
        case ArchKind::PanguEmbedded: return "pangu_embedded";
        case ArchKind::Deci:          return "deci";
        case ArchKind::Step35:        return "step35";
        case ArchKind::Afmoe:         return "afmoe";
        case ArchKind::Nanbeige:      return "nanbeige";
        case ArchKind::GroveMoe:      return "grovemoe";
        default:                      return "unsupported";
    }
}

bool allow_extra_partial_rope(ArchKind kind) {
    return kind == ArchKind::Step35 || kind == ArchKind::MiniCpm3 ||
           kind == ArchKind::Afmoe  || kind == ArchKind::Mimo2;
}

bool extra_moe_uses_n_ff_directly(ArchKind kind) {
    return kind == ArchKind::GraniteSwa;
}

bool allow_extra_per_layer_heads(ArchKind kind) {
    return kind == ArchKind::Mimo2  || kind == ArchKind::Plamo3 ||
           kind == ArchKind::Deci   || kind == ArchKind::Step35;
}

bool allow_extra_mla_arch(const std::string & arch) {
    return arch == "minicpm3";
}

bool try_map_catalog_extra_profile(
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
    auto require_moe = [&]() -> bool {
        if (!is_moe) {
            err = a + " requires expert_count > 0 and expert_used_count > 0";
            handled = true;
            return false;
        }
        return true;
    };

    if (a == "ernie4_5") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::Ernie45;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "ernie4_5-moe") {
        if (!require_moe()) { return false; }
        d.kind             = ArchKind::Ernie45Moe;
        d.rope_mode        = RopeMode::Normal;
        d.ffn_act          = FfnActivation::SwiGlu;
        d.moe.enabled      = true;
        d.moe.gating       = MoeGatingFunc::Softmax;
        d.moe.norm_weights = true;
        d.moe_layer_step   = model.kv_i64(a + ".interleave_moe_layer_step").value_or(0);
        if (d.moe_layer_step <= 0) {
            err = "ernie4_5-moe requires positive interleave_moe_layer_step";
            handled = true;
            return false;
        }
        d.moe.has_shared_expert = (meta.expert_shared_ffn_length > 0);
        handled = true;
        return true;
    }
    if (a == "seed_oss") {
        if (reject_moe()) { return false; }
        d.kind                     = ArchKind::SeedOss;
        d.rope_mode                = RopeMode::Neox;
        d.ffn_act                  = FfnActivation::SwiGlu;
        d.has_attn_post_norm_only  = true;
        d.attn_post_norm_after_res = true;
        d.ffn_norm_optional        = true;
        handled = true;
        return true;
    }
    if (a == "jais2") {
        if (reject_moe()) { return false; }
        d.kind            = ArchKind::Jais2;
        d.norm_kind       = NormKind::LayerNorm;
        d.rope_mode       = RopeMode::Neox;
        d.ffn_act         = FfnActivation::ReluSqr;
        d.use_wo_bias_req = true;
        handled = true;
        return true;
    }
    if (a == "arcee") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::Arcee;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::ReluSqr;
        handled = true;
        return true;
    }
    if (a == "minicpm") {
        d.kind      = ArchKind::MiniCpm;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        if (is_moe) {
            d.moe.enabled           = true;
            d.moe.gating            = MoeGatingFunc::Softmax;
            d.moe.norm_weights      = true;
            d.moe.has_shared_expert = (meta.expert_shared_ffn_length > 0);
        }
        handled = true;
        return true;
    }
    if (a == "minicpm3") {
        if (reject_moe()) { return false; }
        if (meta.kv_lora_rank <= 0 || meta.q_lora_rank <= 0) {
            err = "minicpm3 requires positive attention.q_lora_rank and attention.kv_lora_rank";
            handled = true;
            return false;
        }
        d.kind             = ArchKind::MiniCpm3;
        d.rope_mode        = RopeMode::Neox;
        d.ffn_act          = FfnActivation::SwiGlu;
        d.mla.present      = true;
        d.mla.non_absorbed = true;
        handled = true;
        return true;
    }
    if (a == "granite_swa") {
        d.kind      = ArchKind::GraniteSwa;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        if (is_moe) {
            d.moe.enabled           = true;
            d.moe.gating            = MoeGatingFunc::Softmax;
            d.moe.norm_weights      = true;
            d.moe.has_shared_expert = (meta.expert_shared_ffn_length > 0);
            d.moe.has_fused_shexp_up = d.moe.has_shared_expert;
        }
        handled = true;
        return true;
    }
    if (a == "cohere2moe") {
        if (!require_moe()) { return false; }
        d.kind                    = ArchKind::Cohere2Moe;
        d.norm_kind               = (meta.rms_norm_eps == 0.0f) ? NormKind::LayerNorm : NormKind::RmsNorm;
        d.rope_mode               = RopeMode::Normal;
        d.ffn_act                 = FfnActivation::SwiGlu;
        d.parallel_residual       = true;
        d.parallel_uses_attn_norm = true;
        d.ffn_norm_optional       = true;
        d.moe.enabled             = true;
        d.moe.gating              = MoeGatingFunc::Sigmoid;
        d.moe.norm_weights        = meta.has_expert_weights_norm ? meta.expert_weights_norm : false;
        d.moe.has_shared_expert   = (meta.expert_shared_ffn_length > 0);
        d.shexp_optional          = true;
        d.moe_shared_half_blend   = true;
        d.moe.expert_group_scale  = 0.5f; // cohere2moe.cpp:240-241: 0.5 * (moe + shexp)
        handled = true;
        return true;
    }
    if (a == "exaone-moe") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::ExaoneMoe;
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
    if (a == "smallthinker") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::SmallThinker;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::ReGlu;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Softmax;
        d.moe.norm_weights      = true;
        d.moe.router_from_inp_l = true;
        handled = true;
        return true;
    }
    if (a == "dots1") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::Dots1;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.use_qk_norm           = true;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Softmax;
        d.moe.norm_weights      = meta.has_expert_weights_norm ? meta.expert_weights_norm : false;
        d.moe.has_shared_expert = (model.kv_i64(a + ".expert_shared_count").value_or(0) > 0);
        handled = true;
        return true;
    }
    if (a == "mimo2") {
        if (!require_moe()) { return false; }
        d.kind                 = ArchKind::Mimo2;
        d.rope_mode            = RopeMode::Neox;
        d.ffn_act              = FfnActivation::SwiGlu;
        d.moe.enabled          = true;
        d.moe.gating           = MoeGatingFunc::Sigmoid;
        d.moe.norm_weights     = meta.has_expert_weights_norm ? meta.expert_weights_norm : true;
        d.moe_detect_by_tensor = true;
        handled = true;
        return true;
    }
    if (a == "plamo3") {
        if (reject_moe()) { return false; }
        d.kind                    = ArchKind::Plamo3;
        d.rope_mode               = RopeMode::Neox;
        d.ffn_act                 = FfnActivation::SwiGlu;
        d.residual_style          = ResidualStyle::SandwichNorm;
        d.use_qk_norm             = true;
        d.use_fused_ffn_up_always = true;
        handled = true;
        return true;
    }
    if (a == "qwen") {
        if (reject_moe()) { return false; }
        d.kind          = ArchKind::Qwen1;
        d.rope_mode     = RopeMode::Neox;
        d.ffn_act       = FfnActivation::SwiGlu;
        d.qwen1_half_ff = true;
        handled = true;
        return true;
    }
    if (a == "apertus") {
        if (reject_moe()) { return false; }
        d.kind        = ArchKind::Apertus;
        d.rope_mode   = RopeMode::Neox;
        d.ffn_act     = FfnActivation::XIelu;
        d.use_qk_norm = true;
        handled = true;
        return true;
    }
    if (a == "maincoder") {
        if (reject_moe()) { return false; }
        d.kind               = ArchKind::MainCoder;
        d.rope_mode          = RopeMode::Normal;
        d.ffn_act            = FfnActivation::SwiGlu;
        d.use_qk_norm        = true;
        d.qk_norm_after_rope = true;
        handled = true;
        return true;
    }
    if (a == "hy_v3") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::HyV3;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.use_qk_norm           = true;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Sigmoid;
        d.moe.norm_weights      = meta.has_expert_weights_norm ? meta.expert_weights_norm : false;
        d.moe.has_shared_expert = true;
        d.shexp_optional        = true;
        d.moe_detect_by_tensor  = true;
        handled = true;
        return true;
    }
    if (a == "pangu-embedded") {
        if (reject_moe()) { return false; }
        d.kind              = ArchKind::PanguEmbedded;
        d.rope_mode         = RopeMode::Neox;
        d.ffn_act           = FfnActivation::SwiGlu;
        d.use_wo_bias_req   = true;
        d.ignore_rope_freqs = true;
        handled = true;
        return true;
    }
    if (a == "deci") {
        if (reject_moe()) { return false; }
        d.kind                   = ArchKind::Deci;
        d.rope_mode              = RopeMode::Normal;
        d.ffn_act                = FfnActivation::SwiGlu;
        d.allow_zero_attn_or_ffn = true;
        d.attn_norm_optional     = true;
        d.ffn_norm_optional      = true;
        handled = true;
        return true;
    }
    if (a == "step35") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::Step35;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.use_qk_norm           = true;
        d.qk_norm_optional      = true;
        d.attn_gate_kind        = 1; // head-wise [n_embd, n_head_l]
        d.attn_gate_optional    = true;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Sigmoid;
        d.moe.norm_weights      = meta.has_expert_weights_norm ? meta.expert_weights_norm : false;
        d.moe.has_shared_expert = (meta.expert_shared_ffn_length > 0);
        d.shexp_optional        = true;
        d.moe_detect_by_tensor  = true;
        handled = true;
        return true;
    }
    if (a == "afmoe") {
        if (!require_moe()) { return false; }
        d.kind                  = ArchKind::Afmoe;
        d.rope_mode             = RopeMode::Neox;
        d.ffn_act               = FfnActivation::SwiGlu;
        d.residual_style        = ResidualStyle::SandwichNorm;
        d.use_qk_norm           = true;
        d.attn_gate_kind        = 2; // dim-wise [n_embd, n_head_l * hd_k]
        d.attn_gate_optional    = false;
        d.exp_probs_b_required  = true;
        d.moe.enabled           = true;
        d.moe.gating            = MoeGatingFunc::Sigmoid;
        d.moe.norm_weights      = meta.has_expert_weights_norm ? meta.expert_weights_norm : false;
        d.moe.has_shared_expert = (model.kv_i64(a + ".expert_shared_count").value_or(0) > 0);
        handled = true;
        return true;
    }
    if (a == "nanbeige") {
        if (reject_moe()) { return false; }
        d.kind      = ArchKind::Nanbeige;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        handled = true;
        return true;
    }
    if (a == "grovemoe") {
        if (!require_moe()) { return false; }
        d.kind             = ArchKind::GroveMoe;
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

ArchValidationResult finalize_catalog_extra_hparams(const NativeGgufModel & model, ModelArchDesc & d) {
    const ModelMetadata & meta = model.metadata();
    const std::string & a = meta.architecture;

    if (d.kind == ArchKind::MiniCpm || d.kind == ArchKind::MiniCpm3) {
        const float def_embd = 12.0f;
        const float def_res  = 1.4f / std::sqrt(static_cast<float>(d.n_layers));
        const float def_ls   = 256.0f / static_cast<float>(d.n_embd);
        d.embd_scale     = static_cast<float>(model.kv_f64(a + ".embedding_scale").value_or(def_embd));
        d.residual_scale = static_cast<float>(model.kv_f64(a + ".residual_scale").value_or(def_res));
        const float f_ls = static_cast<float>(model.kv_f64(a + ".logit_scale").value_or(def_ls));
        if (!(f_ls > 0.0f) || !std::isfinite(f_ls)) {
            return fail_arch(a + " logit_scale must be finite and > 0");
        }
        // minicpm.cpp reuses granite::graph (1 / f_logit_scale); minicpm3.cpp:231 multiplies by 256/n_embd.
        d.logit_scale = (d.kind == ArchKind::MiniCpm3) ? def_ls : (1.0f / f_ls);
        return {true, {}};
    }
    if (d.kind == ArchKind::GraniteSwa) {
        d.embd_scale     = static_cast<float>(model.kv_f64(a + ".embedding_scale").value_or(1.0));
        d.residual_scale = static_cast<float>(model.kv_f64(a + ".residual_scale").value_or(1.0));
        const float attn_sc = static_cast<float>(model.kv_f64(a + ".attention.scale").value_or(0.0));
        if (attn_sc > 0.0f) { d.attn_scale = attn_sc; }
        const float ls = static_cast<float>(model.kv_f64(a + ".logit_scale").value_or(1.0));
        if (!(ls > 0.0f) || !std::isfinite(ls)) {
            return fail_arch("granite_swa logit_scale must be finite and > 0");
        }
        d.logit_scale = 1.0f / ls;
        if (d.sliding_window <= 0 || meta.sliding_window_pattern.empty()) {
            return fail_arch("granite_swa requires attention.sliding_window and sliding_window_pattern");
        }
        apply_extra_swa_pattern(d, 0, false, meta.sliding_window_pattern);
        if (auto rp = model.kv_i64_array(a + ".attention.rope_pattern")) {
            if (static_cast<int64_t>(rp->size()) != d.n_layers) {
                return fail_arch("granite_swa rope_pattern length mismatch vs block_count");
            }
            d.use_rope_layer.assign(static_cast<size_t>(d.n_layers), 0u);
            for (int64_t il = 0; il < d.n_layers; ++il) {
                d.use_rope_layer[static_cast<size_t>(il)] = ((*rp)[static_cast<size_t>(il)] != 0) ? 1u : 0u;
            }
        }
        return {true, {}};
    }
    if (d.kind == ArchKind::Cohere2Moe) {
        d.logit_scale = static_cast<float>(model.kv_f64(a + ".logit_scale").value_or(1.0));
        if (d.sliding_window > 0) {
            apply_extra_swa_pattern(d, 4, false, meta.sliding_window_pattern);
            d.use_rope_layer.assign(static_cast<size_t>(d.n_layers), 0u);
            for (int64_t il = 0; il < d.n_layers; ++il) {
                const bool use_r = (d.is_swa_layer[static_cast<size_t>(il)] != 0) ||
                                   (il < meta.leading_dense_block_count);
                d.use_rope_layer[static_cast<size_t>(il)] = use_r ? 1u : 0u;
            }
            d.rope_freq_base_swa = d.rope_freq_base;
        }
        return {true, {}};
    }
    if (d.kind == ArchKind::ExaoneMoe) {
        const int64_t n_sh = model.kv_i64(a + ".expert_shared_count").value_or(0);
        if (n_sh < 0) { return fail_arch("exaone-moe invalid expert_shared_count"); }
        d.moe.n_expert_shared   = n_sh;
        d.moe.n_ff_shexp        = (meta.expert_shared_ffn_length > 0) ? meta.expert_shared_ffn_length : d.moe.n_ff_exp;
        d.moe.has_shared_expert = (d.moe.n_ff_shexp > 0);
        if (d.sliding_window <= 0) { d.sliding_window = 128; }
        apply_extra_swa_pattern(d, 4, false, meta.sliding_window_pattern);
        d.use_rope_layer = d.is_swa_layer; // exaone-moe.cpp:7
        d.rope_freq_base_swa = (meta.rope_freq_base_swa > 0.0f) ? meta.rope_freq_base_swa : d.rope_freq_base;
        return {true, {}};
    }
    if (d.kind == ArchKind::SmallThinker) {
        if (d.sliding_window > 0) {
            d.sliding_window = 4096; // smallthinker.cpp:8
            apply_extra_swa_pattern(d, 4, true, meta.sliding_window_pattern);
            d.use_rope_layer.assign(static_cast<size_t>(d.n_layers), 0u);
            for (int64_t il = 0; il < d.n_layers; ++il) {
                d.use_rope_layer[static_cast<size_t>(il)] = ((il % 4) != 0) ? 1u : 0u;
            }
            d.rope_freq_base_swa = (meta.rope_freq_base_swa > 0.0f) ? meta.rope_freq_base_swa : d.rope_freq_base;
        }
        return {true, {}};
    }
    if (d.kind == ArchKind::Dots1 || d.kind == ArchKind::Afmoe) {
        const int64_t n_sh = model.kv_i64(a + ".expert_shared_count").value_or(0);
        if (n_sh < 0) { return fail_arch(a + " invalid expert_shared_count"); }
        d.moe.n_expert_shared   = n_sh;
        d.moe.n_ff_shexp        = d.moe.n_ff_exp * n_sh;
        d.moe.has_shared_expert = (n_sh > 0);
        if (d.kind == ArchKind::Afmoe) {
            d.embd_scale = std::sqrt(static_cast<float>(d.n_embd)); // afmoe.cpp:122
            if (d.sliding_window > 0) {
                apply_extra_swa_pattern(d, 4, false, meta.sliding_window_pattern);
                d.rope_freq_base_swa = (meta.rope_freq_base_swa > 0.0f) ? meta.rope_freq_base_swa : d.rope_freq_base;
            }
            const int64_t no_rope_step = model.kv_i64(a + ".attention.no_rope_layer_step").value_or(0);
            if (no_rope_step > 0) {
                d.use_rope_layer.assign(static_cast<size_t>(d.n_layers), 0u);
                for (int64_t il = 0; il < d.n_layers; ++il) {
                    d.use_rope_layer[static_cast<size_t>(il)] = (((il + 1) % no_rope_step) != 0) ? 1u : 0u;
                }
            }
        }
        return {true, {}};
    }
    if (d.kind == ArchKind::HyV3) {
        d.moe.n_ff_shexp = (meta.expert_shared_ffn_length > 0) ? meta.expert_shared_ffn_length : d.moe.n_ff_exp;
        d.moe.has_shared_expert = (d.moe.n_ff_shexp > 0);
        return {true, {}};
    }
    if (d.kind == ArchKind::Mimo2) {
        if (auto r = load_per_layer_head_ff_arrays(model, a, d, false); !r) { return r; }
        const float vs = static_cast<float>(model.kv_f64(a + ".attention.value_scale").value_or(1.0));
        if (!std::isfinite(vs) || vs == 0.0f) { return fail_arch("mimo2 invalid attention.value_scale"); }
        d.attn_value_scale = vs;
        if (d.sliding_window <= 0 || meta.sliding_window_pattern.empty()) {
            return fail_arch("mimo2 requires attention.sliding_window and sliding_window_pattern");
        }
        apply_extra_swa_pattern(d, 0, false, meta.sliding_window_pattern);
        d.rope_freq_base_swa = (meta.rope_freq_base_swa > 0.0f) ? meta.rope_freq_base_swa : d.rope_freq_base;
        return {true, {}};
    }
    if (d.kind == ArchKind::Plamo3) {
        if (auto r = load_per_layer_head_ff_arrays(model, a, d, false); !r) { return r; }
        if (d.sliding_window > 0) {
            apply_extra_swa_pattern(d, 8, false, meta.sliding_window_pattern);
            d.rope_freq_base_swa = (meta.rope_freq_base_swa > 0.0f) ? meta.rope_freq_base_swa : d.rope_freq_base;
        }
        return {true, {}};
    }
    if (d.kind == ArchKind::Deci) {
        auto r = load_per_layer_head_ff_arrays(model, a, d, true);
        if (!r) { return r; }
        for (int64_t il = 0; il < d.n_layers; ++il) {
            if (d.head_at(il) == 0 || d.head_kv_at(il) == 0) {
                d.kv_source_layer[static_cast<size_t>(il)] = -2;
            }
        }
        return {true, {}};
    }
    if (d.kind == ArchKind::Step35) {
        if (auto r = load_per_layer_head_ff_arrays(model, a, d, false); !r) { return r; }
        if (d.sliding_window <= 0 || meta.sliding_window_pattern.empty()) {
            return fail_arch("step35 requires attention.sliding_window and sliding_window_pattern");
        }
        apply_extra_swa_pattern(d, 0, false, meta.sliding_window_pattern);
        d.rope_freq_base_swa = (meta.rope_freq_base_swa > 0.0f) ? meta.rope_freq_base_swa : d.rope_freq_base;
        // step35.cpp:9 full-attention layers use half of rope_dim.
        d.rope_dim_per_layer.resize(static_cast<size_t>(d.n_layers), d.rope_dim);
        for (int64_t il = 0; il < d.n_layers; ++il) {
            if (!d.is_swa_layer[static_cast<size_t>(il)]) {
                const int64_t half_r = d.rope_dim / 2;
                if (half_r <= 0 || (half_r % 2) != 0) {
                    return fail_arch("step35 full-attention rope_dim/2 must be positive and even");
                }
                d.rope_dim_per_layer[static_cast<size_t>(il)] = half_r;
            }
        }
        std::string err;
        if (!read_f32_scalar_or_arr(model, a + ".swiglu_clamp_exp", d.n_layers, false, d.moe.swiglu_clamp_exp, err) ||
            !read_f32_scalar_or_arr(model, a + ".swiglu_clamp_shexp", d.n_layers, false, d.moe.swiglu_clamp_shexp, err)) {
            return fail_arch(err);
        }
        return {true, {}};
    }
    if (d.kind == ArchKind::Apertus) {
        std::string err;
        if (!read_f32_scalar_or_arr(model, a + ".xielu.alpha_n", d.n_layers, true, d.xielu_alpha_n, err) ||
            !read_f32_scalar_or_arr(model, a + ".xielu.alpha_p", d.n_layers, true, d.xielu_alpha_p, err) ||
            !read_f32_scalar_or_arr(model, a + ".xielu.beta",    d.n_layers, true, d.xielu_beta,    err) ||
            !read_f32_scalar_or_arr(model, a + ".xielu.eps",     d.n_layers, true, d.xielu_eps,     err)) {
            return fail_arch(err);
        }
        const int64_t n_vo = model.kv_i64(a + ".vocab_size_output").value_or(0);
        if (n_vo < 0 || n_vo > d.n_vocab) {
            return fail_arch("apertus vocab_size_output exceeds tokenizer vocab_size");
        }
        d.n_vocab_out = n_vo;
        return {true, {}};
    }
    if (d.kind == ArchKind::Qwen1) {
        if (d.n_ff <= 0 || (d.n_ff % 2) != 0) {
            return fail_arch("qwen v1 requires positive even feed_forward_length (splits to n_ff/2)");
        }
        return {true, {}};
    }
    if (d.kind == ArchKind::Nanbeige) {
        const int64_t n_loops = model.kv_i64(a + ".num_loops").value_or(1);
        if (n_loops < 1 || n_loops > 16 || d.n_layers > 512 / n_loops) {
            return fail_arch("nanbeige invalid num_loops=" + std::to_string(n_loops));
        }
        d.n_phys_layers        = d.n_layers;
        d.n_loops              = n_loops;
        d.skip_loop_final_norm = model.kv_bool(a + ".skip_loop_final_norm").value_or(false);
        if (n_loops > 1) {
            const int64_t total_l = d.n_phys_layers * n_loops;
            d.is_swa_layer.resize(static_cast<size_t>(total_l));
            d.head_dim_k_per_layer.resize(static_cast<size_t>(total_l));
            d.head_dim_v_per_layer.resize(static_cast<size_t>(total_l));
            d.n_head_kv_per_layer.resize(static_cast<size_t>(total_l));
            d.kv_source_layer.resize(static_cast<size_t>(total_l));
            for (int64_t j = 1; j < n_loops; ++j) {
                for (int64_t i = 0; i < d.n_phys_layers; ++i) {
                    const size_t dst = static_cast<size_t>(i + j * d.n_phys_layers);
                    const size_t src = static_cast<size_t>(i);
                    d.is_swa_layer[dst]         = d.is_swa_layer[src];
                    d.head_dim_k_per_layer[dst] = d.head_dim_k_per_layer[src];
                    d.head_dim_v_per_layer[dst] = d.head_dim_v_per_layer[src];
                    d.n_head_kv_per_layer[dst]  = d.n_head_kv_per_layer[src];
                    d.kv_source_layer[dst]      = -1; // each loop owns distinct KV slot
                }
            }
            d.n_layers = total_l;
        }
        return {true, {}};
    }
    if (d.kind == ArchKind::GroveMoe) {
        const int64_t n_ge = model.kv_i64(a + ".experts_per_group").value_or(0);
        if (n_ge <= 0 || (d.moe.n_expert % n_ge) != 0) {
            return fail_arch("grovemoe requires positive experts_per_group dividing expert_count");
        }
        const float gs = static_cast<float>(model.kv_f64(a + ".expert_group_scale").value_or(1.0));
        if (!std::isfinite(gs)) {
            return fail_arch("grovemoe expert_group_scale must be finite");
        }
        const int64_t n_ff_ch = model.kv_i64(a + ".expert_chunk_feed_forward_length").value_or(d.head_dim_k);
        if (n_ff_ch <= 0) {
            return fail_arch("grovemoe invalid expert_chunk_feed_forward_length");
        }
        d.moe.n_group_experts    = n_ge;
        d.moe.expert_group_scale = gs;
        d.moe.n_ff_chexp         = n_ff_ch;
        return {true, {}};
    }
    return {true, {}};
}

} // namespace zwaan::native::detail
