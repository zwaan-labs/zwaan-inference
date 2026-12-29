// Zwaan Z10-Final Wave 1.5 Dense / MLA-Next Architecture Catalog & Strict Validator.
// Covers: mistral4, mobilellm, gptj, graniteswitch, deepseek32, deepseek4, deepseek41,
//         glm-dsa, glm5-next, bailingmoe3, minimax-m3, mistral-large4, hy_v4, hy_v4_flash.
// Zero llama.cpp dependencies (pure libggml-base metadata & tensor checks).

#include "zwaan_w4_dense.h"
#include "zwaan_arch_granite_switch.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace zwaan::native {

namespace {

std::vector<int64_t> read_i64_arr_or_empty(const NativeGgufModel & m, const std::string & key) {
    if (auto v = m.kv_i64_array(key)) { return *v; }
    return {};
}

std::vector<uint32_t> to_u32_vec(const std::vector<int64_t> & in) {
    std::vector<uint32_t> out;
    out.reserve(in.size());
    for (int64_t v : in) { out.push_back(static_cast<uint32_t>(std::max<int64_t>(0, v))); }
    return out;
}

std::vector<uint64_t> to_u64_vec(const std::vector<int64_t> & in) {
    std::vector<uint64_t> out;
    out.reserve(in.size());
    for (int64_t v : in) { out.push_back(static_cast<uint64_t>(v)); }
    return out;
}

void parse_mla_next_meta(const NativeGgufModel & m, const ModelArchDesc & d, Z10fW4Weights & w4) {
    const ModelMetadata & meta = m.metadata();
    const std::string & a = meta.architecture;
    const int64_t L = d.n_layers;

    w4.use_ihc = (d.kind == ArchKind::HyV4 || d.kind == ArchKind::HyV4Flash);
    w4.use_mhc = (d.kind == ArchKind::DeepSeek4 || d.kind == ArchKind::DeepSeek41 || d.kind == ArchKind::Glm5Next);
    if (w4.use_ihc || w4.use_mhc) {
        w4.hc_mult           = m.kv_i64(a + ".hyper_connection.count").value_or(4);
        w4.hc_sinkhorn_iters = m.kv_i64(a + ".hyper_connection.sinkhorn_iterations").value_or(20);
        w4.hc_eps            = static_cast<float>(m.kv_f64(a + ".hyper_connection.epsilon").value_or(1e-6));
        w4.hc_magnitude      = static_cast<float>(m.kv_f64(a + ".hyper_connection.magnitude").value_or(2.0));
    }

    w4.q_lora_rank   = meta.q_lora_rank;
    w4.kv_lora_rank  = meta.kv_lora_rank;
    w4.hd_k_mla      = m.kv_i64(a + ".attention.key_length_mla").value_or(meta.key_length);
    w4.hd_v_mla      = m.kv_i64(a + ".attention.value_length_mla").value_or(meta.value_length);
    w4.o_lora_rank   = m.kv_i64(a + ".attention.o_lora_rank").value_or(0);
    w4.o_group_count = m.kv_i64(a + ".attention.o_group_count").value_or(1);
    if (w4.o_group_count <= 0) { w4.o_group_count = 1; }

    w4.idx_n_head         = m.kv_i64(a + ".attention.indexer.head_count").value_or(0);
    w4.idx_head_size      = m.kv_i64(a + ".attention.indexer.key_length").value_or(0);
    w4.idx_top_k          = m.kv_i64(a + ".attention.indexer.top_k").value_or(0);
    w4.idx_kpool          = m.kv_i64(a + ".attention.indexer.kpool").value_or(0);
    w4.idx_kpool_sel_tail = m.kv_bool(a + ".attention.indexer.kpool_select_tail").value_or(false);
    w4.idx_block_size     = m.kv_i64(a + ".attention.indexer.block_size").value_or(0);
    w4.idx_local_blocks   = m.kv_i64(a + ".attention.indexer.local_blocks").value_or(0);

    w4.leading_dense        = meta.leading_dense_block_count;
    w4.hash_layer_count     = m.kv_i64(a + ".hash_layer_count").value_or(0);
    w4.n_expert_latent      = m.kv_i64(a + ".expert_latent_length").value_or(0);
    w4.swiglu_clamp_exp     = static_cast<float>(m.kv_f64(a + ".swiglu_clamp_exp").value_or(0.0));
    w4.swiglu_clamp_shexp   = static_cast<float>(m.kv_f64(a + ".swiglu_clamp_shexp").value_or(0.0));
    w4.kda_safe_gate        = m.kv_bool(a + ".kda.safe_gate").value_or(d.kind == ArchKind::BailingMoe3);
    w4.kda_gate_lower_bound = static_cast<float>(m.kv_f64(a + ".kda.gate_lower_bound").value_or(0.0));
    w4.attn_gate_per_head   = (d.kind == ArchKind::BailingMoe3);
    w4.compress_rope_base   = static_cast<float>(
        m.kv_f64(a + ".attention.compress_rope_freq_base").value_or(d.rope_freq_base));

    w4.compress_ratio.assign(static_cast<size_t>(L), 0);
    auto cr = read_i64_arr_or_empty(m, a + ".attention.compress_ratios");
    for (size_t i = 0; i < cr.size() && i < static_cast<size_t>(L); ++i) {
        w4.compress_ratio[i] = cr[i];
    }

    w4.kv_source_layer.assign(static_cast<size_t>(L), -1);
    auto kvs = read_i64_arr_or_empty(m, a + ".attention.kv_source_layers");
    if (kvs.empty()) { kvs = read_i64_arr_or_empty(m, a + ".attention.kv_source_map"); }
    for (size_t i = 0; i < kvs.size() && i < static_cast<size_t>(L); ++i) {
        const int64_t src = kvs[i];
        if (src >= 0 && src < static_cast<int64_t>(i)) {
            w4.kv_source_layer[i] = static_cast<int32_t>(src);
        }
    }

    w4.idx_source_layer.assign(static_cast<size_t>(L), -1);
    auto idxs = read_i64_arr_or_empty(m, a + ".attention.indexer.source_layers");
    for (size_t i = 0; i < idxs.size() && i < static_cast<size_t>(L); ++i) {
        const int64_t src = idxs[i];
        if (src >= 0 && src < static_cast<int64_t>(i)) {
            w4.idx_source_layer[i] = static_cast<int32_t>(src);
        }
    }

    w4.use_rope_layer.assign(static_cast<size_t>(L), 1u);
    auto rp = read_i64_arr_or_empty(m, a + ".attention.rope_pattern");
    for (size_t i = 0; i < rp.size() && i < static_cast<size_t>(L); ++i) {
        w4.use_rope_layer[i] = (rp[i] != 0) ? 1u : 0u;
    }

    w4.is_swa_layer.assign(static_cast<size_t>(L), 0u);
    auto swa_p = read_i64_arr_or_empty(m, a + ".attention.sliding_window_pattern");
    for (size_t i = 0; i < swa_p.size() && i < static_cast<size_t>(L); ++i) {
        w4.is_swa_layer[i] = (swa_p[i] != 0) ? 1u : 0u;
    }

    w4.is_kda_layer.assign(static_cast<size_t>(L), 0u);
    if (d.kind == ArchKind::Glm5Next || d.kind == ArchKind::BailingMoe3) {
        for (int64_t il = 0; il < L; ++il) {
            if (d.head_kv_at(il) == 0 || m.find_tensor("blk." + std::to_string(il) + ".ssm_conv1d_q.weight") != nullptr) {
                w4.is_kda_layer[static_cast<size_t>(il)] = 1u;
            }
        }
    }

    w4.is_indexer_full.assign(static_cast<size_t>(L), 0u);
    auto itypes = read_i64_arr_or_empty(m, a + ".attention.indexer.types");
    if (!itypes.empty()) {
        for (size_t i = 0; i < itypes.size() && i < static_cast<size_t>(L); ++i) {
            w4.is_indexer_full[i] = (itypes[i] != 0) ? 1u : 0u;
        }
    } else if (w4.idx_top_k > 0) {
        for (int64_t il = 0; il < L; ++il) {
            if (!w4.is_kda_layer[static_cast<size_t>(il)] && w4.idx_source_layer[static_cast<size_t>(il)] < 0) {
                w4.is_indexer_full[static_cast<size_t>(il)] = 1u;
            }
        }
    }

    // Optional Engram PLE metadata (deepseek41 / hy_v4_flash).
    w4.ple_ngram_size      = m.kv_i64(a + ".ple.ngram_size").value_or(0);
    w4.ple_heads_per_ngram = m.kv_i64(a + ".ple.heads_per_ngram").value_or(0);
    w4.ple_n_heads         = m.kv_i64(a + ".ple.n_heads").value_or(0);
    w4.ple_head_dim        = m.kv_i64(a + ".ple.head_dim").value_or(0);
    w4.engram_pad_id       = static_cast<int32_t>(m.kv_i64(a + ".engram.pad_token_id").value_or(0));
    w4.ple_head_vocab_sizes  = to_u32_vec(read_i64_arr_or_empty(m, a + ".ple.head_vocab_sizes"));
    w4.ple_head_offsets      = to_u32_vec(read_i64_arr_or_empty(m, a + ".ple.head_offsets"));
    w4.ple_layer_multipliers = to_u64_vec(read_i64_arr_or_empty(m, a + ".ple.layer_multipliers"));
    w4.engram_token_map      = read_i64_arr_or_empty(m, a + ".engram.token_map");

    w4.is_ple_layer.assign(static_cast<size_t>(L), 0u);
    for (int64_t il = 0; il < L; ++il) {
        if (m.find_tensor("blk." + std::to_string(il) + ".engram_kv.weight") != nullptr) {
            w4.is_ple_layer[static_cast<size_t>(il)] = 1u;
        }
    }
}

ArchValidationResult validate_moe_layer(
        const NativeGgufModel & m,
        ModelArchDesc &         d,
        const Z10fW4Weights &   w4,
        int64_t                 il,
        const std::string &     p) {
    using detail::check_tensor_1d;
    using detail::check_tensor_2d;
    using detail::check_tensor_3d;
    bool present = false;
    int32_t dt = -1;
    auto & bf = d.layer_biases[static_cast<size_t>(il)];

    if (il < w4.leading_dense || !d.moe.enabled) {
        auto r = check_tensor_2d(m, p + "ffn_gate.weight", d.n_embd, d.n_ff, true, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(m, p + "ffn_up.weight", d.n_embd, d.n_ff, true, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
        return check_tensor_2d(m, p + "ffn_down.weight", d.n_ff, d.n_embd, true, present, dt, d.tensor_dtype_counts);
    }

    bf.has_moe = true;
    const bool is_hash_layer = (il < w4.hash_layer_count) &&
                               (m.find_tensor(p + "ffn_gate_tid2eid.weight") != nullptr);
    if (is_hash_layer) {
        auto r = check_tensor_2d(m, p + "ffn_gate_tid2eid.weight",
                                 d.moe.n_expert_used, d.n_vocab, true, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
    } else {
        auto r = check_tensor_2d(m, p + "ffn_gate_inp.weight",
                                 d.n_embd, d.moe.n_expert, true, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(m, p + "exp_probs_b.bias", d.moe.n_expert,
                            false, true, bf.has_moe_exp_probs_b, d.tensor_dtype_counts);
        if (!r) { return r; }
        if (bf.has_moe_exp_probs_b) { d.moe.has_exp_probs_b = true; }
    }

    const int64_t exp_in = (w4.n_expert_latent > 0) ? w4.n_expert_latent : d.n_embd;
    if (w4.n_expert_latent > 0) {
        auto r = check_tensor_2d(m, p + "ffn_routed_down.weight",
                                 d.n_embd, exp_in, true, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(m, p + "ffn_routed_up.weight",
                            exp_in, d.n_embd, true, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
    }

    auto r = check_tensor_3d(m, p + "ffn_gate_exps.weight",
                             exp_in, d.moe.n_ff_exp, d.moe.n_expert, true, present, d.tensor_dtype_counts);
    if (!r) { return r; }
    r = check_tensor_3d(m, p + "ffn_up_exps.weight",
                        exp_in, d.moe.n_ff_exp, d.moe.n_expert, true, present, d.tensor_dtype_counts);
    if (!r) { return r; }
    r = check_tensor_3d(m, p + "ffn_down_exps.weight",
                        d.moe.n_ff_exp, exp_in, d.moe.n_expert, true, present, d.tensor_dtype_counts);
    if (!r) { return r; }

    if (d.moe.n_ff_shexp > 0 && m.find_tensor(p + "ffn_gate_shexp.weight") != nullptr) {
        r = check_tensor_2d(m, p + "ffn_gate_shexp.weight",
                            d.n_embd, d.moe.n_ff_shexp, true, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(m, p + "ffn_up_shexp.weight",
                            d.n_embd, d.moe.n_ff_shexp, true, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(m, p + "ffn_down_shexp.weight",
                            d.moe.n_ff_shexp, d.n_embd, true, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
        bf.has_shared_expert = true;
    }
    return {true, {}};
}

} // namespace

const char * w4_dense_arch_kind_name(ArchKind kind) {
    switch (kind) {
        case ArchKind::Mistral4:      return "mistral4";
        case ArchKind::MobileLlm:     return "mobilellm";
        case ArchKind::GptJ:          return "gptj";
        case ArchKind::GraniteSwitch: return "graniteswitch";
        case ArchKind::DeepSeek32:    return "deepseek32";
        case ArchKind::DeepSeek4:     return "deepseek4";
        case ArchKind::DeepSeek41:    return "deepseek41";
        case ArchKind::GlmDsa:        return "glm-dsa";
        case ArchKind::Glm5Next:      return "glm5-next";
        case ArchKind::BailingMoe3:   return "bailingmoe3";
        case ArchKind::MiniMaxM3:     return "minimax-m3";
        case ArchKind::MistralLarge4: return "mistral-large4";
        case ArchKind::HyV4:          return "hy_v4";
        case ArchKind::HyV4Flash:     return "hy_v4_flash";
        default:                      return "unsupported";
    }
}

bool try_map_w4_dense_profile(
        const NativeGgufModel & model,
        ModelArchDesc &         d,
        std::string &           err,
        bool &                  handled) {
    handled = false;
    const ModelMetadata & meta = model.metadata();
    const std::string & a = meta.architecture;
    const bool is_moe = (meta.expert_count > 0 || meta.expert_used_count > 0);

    if (a == "mistral4") {
        handled = true;
        if (meta.kv_lora_rank <= 0) {
            err = "mistral4 requires positive attention.kv_lora_rank for MLA";
            return false;
        }
        d.kind      = ArchKind::Mistral4;
        d.rope_mode = RopeMode::Normal;
        d.ffn_act   = FfnActivation::SwiGlu;
        if (is_moe) {
            d.moe.enabled           = true;
            d.moe.norm_weights      = meta.has_expert_weights_norm ? meta.expert_weights_norm : false;
            d.moe.gating            = MoeGatingFunc::Softmax;
            d.moe.has_shared_expert = true;
        }
        return true;
    }
    if (a == "mobilellm") {
        handled = true;
        if (is_moe) { err = "mobilellm does not support MoE"; return false; }
        d.kind      = ArchKind::MobileLlm;
        d.rope_mode = RopeMode::Normal;
        return true;
    }
    if (a == "gptj") {
        handled = true;
        if (is_moe) { err = "gptj does not support MoE"; return false; }
        d.kind                   = ArchKind::GptJ;
        d.norm_kind              = NormKind::LayerNorm;
        d.ffn_act                = FfnActivation::Gelu;
        d.rope_mode              = RopeMode::Neox;
        d.parallel_residual      = true;
        d.parallel_uses_attn_norm= true;
        d.ffn_norm_optional      = true;
        return true;
    }
    if (a == "graniteswitch") {
        handled = true;
        if (is_moe) { err = "graniteswitch does not support MoE"; return false; }
        d.kind           = ArchKind::GraniteSwitch;
        d.rope_mode      = RopeMode::Neox;
        d.embd_scale     = static_cast<float>(model.kv_f64(a + ".embedding_scale").value_or(1.0));
        d.residual_scale = static_cast<float>(model.kv_f64(a + ".residual_scale").value_or(1.0));
        d.attn_scale     = static_cast<float>(model.kv_f64(a + ".attention.scale").value_or(0.0));
        d.logit_scale    = static_cast<float>(model.kv_f64(a + ".logit_scale").value_or(1.0));
        return true;
    }

    auto set_mla_next = [&](ArchKind k, RopeMode rm, MoeGatingFunc def_gate, bool sh_opt) {
        handled = true;
        d.kind      = k;
        d.rope_mode = rm;
        d.ffn_act   = FfnActivation::SwiGlu;
        d.final_logit_softcap = meta.final_logit_softcap;
        if (is_moe) {
            d.moe.enabled           = true;
            d.moe.gating            = def_gate;
            d.moe.norm_weights      = meta.has_expert_weights_norm ? meta.expert_weights_norm : true;
            d.moe.has_shared_expert = (meta.expert_shared_ffn_length > 0) ||
                                      (model.kv_i64(a + ".expert_shared_count").value_or(0) > 0);
            d.shexp_optional        = sh_opt;
        }
    };

    if      (a == "deepseek32")     { set_mla_next(ArchKind::DeepSeek32,    RopeMode::Normal, MoeGatingFunc::Sigmoid,      true); }
    else if (a == "deepseek4")      { set_mla_next(ArchKind::DeepSeek4,     RopeMode::Normal, MoeGatingFunc::SqrtSoftplus, true); }
    else if (a == "deepseek41")     { set_mla_next(ArchKind::DeepSeek41,    RopeMode::Normal, MoeGatingFunc::SqrtSoftplus, true); }
    else if (a == "glm-dsa")        { set_mla_next(ArchKind::GlmDsa,        RopeMode::Normal, MoeGatingFunc::Sigmoid,      true); }
    else if (a == "glm5-next")      { set_mla_next(ArchKind::Glm5Next,      RopeMode::Normal, MoeGatingFunc::Sigmoid,      true); }
    else if (a == "bailingmoe3")    { set_mla_next(ArchKind::BailingMoe3,   RopeMode::Normal, MoeGatingFunc::Sigmoid,      true); }
    else if (a == "minimax-m3")     { set_mla_next(ArchKind::MiniMaxM3,     RopeMode::Neox,   MoeGatingFunc::Sigmoid,      true); }
    else if (a == "mistral-large4") { set_mla_next(ArchKind::MistralLarge4, RopeMode::Normal, MoeGatingFunc::Softmax,      true); }
    else if (a == "hy_v4")          { set_mla_next(ArchKind::HyV4,          RopeMode::Normal, MoeGatingFunc::Sigmoid,      true); }
    else if (a == "hy_v4_flash")    { set_mla_next(ArchKind::HyV4Flash,     RopeMode::Normal, MoeGatingFunc::Sigmoid,      true); }
    else                            { return false; }

    return true;
}

ArchValidationResult finalize_w4_dense_hparams(const NativeGgufModel & model, ModelArchDesc & d) {
    using detail::fail_arch;
    const std::string & a = d.arch_name;
    if (d.kind == ArchKind::MobileLlm) {
        const int64_t n_loops = model.kv_i64(a + ".num_loops").value_or(1);
        const int64_t n_phys  = model.kv_i64(a + ".num_phys_layers").value_or(d.n_layers);
        if (n_loops < 1 || n_loops > 16) {
            return fail_arch("mobilellm invalid num_loops=" + std::to_string(n_loops));
        }
        if (n_phys < 1 || n_phys > d.n_layers) {
            return fail_arch("mobilellm invalid num_phys_layers=" + std::to_string(n_phys));
        }
        if (n_loops > 1 && n_phys == d.n_layers) {
            d.n_phys_layers = d.n_layers;
            d.n_loops       = n_loops;
            if (d.n_layers > 512 / n_loops) {
                return fail_arch("mobilellm total looped layers exceeds 512");
            }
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
                    d.kv_source_layer[dst]      = d.kv_source_layer[src];
                }
            }
            d.n_layers = total_l;
        }
    }
    return {true, {}};
}

ArchValidationResult validate_w4_dense_arch(const NativeGgufModel & model, ModelArchDesc & d) {
    using detail::fail_arch;
    using detail::check_tensor_1d;
    using detail::check_tensor_2d;
    using detail::check_tensor_3d;

    if (d.kind == ArchKind::GraniteSwitch) {
        return granite_switch::validate_arch(model, d);
    }

    const ModelMetadata & meta = model.metadata();
    const std::string & a = meta.architecture;
    Z10fW4Weights w4{};
    parse_mla_next_meta(model, d, w4);

    if (w4.use_ihc || w4.use_mhc) {
        if (w4.hc_mult < 1 || w4.hc_mult > 8) {
            return fail_arch(a + " invalid hyper_connection.count=" + std::to_string(w4.hc_mult));
        }
        if (w4.use_mhc && (w4.hc_sinkhorn_iters < 1 || w4.hc_sinkhorn_iters > 256)) {
            return fail_arch(a + " invalid hyper_connection.sinkhorn_iterations");
        }
    }
    if (d.kind == ArchKind::BailingMoe3 && w4.kda_safe_gate && !(w4.kda_gate_lower_bound < 0.0f)) {
        return fail_arch("bailingmoe3 requires negative kda.gate_lower_bound when kda.safe_gate is true");
    }

    const bool is_raw_mla = (d.kind == ArchKind::DeepSeek4 || d.kind == ArchKind::DeepSeek41);
    const bool is_gqa_msa = (d.kind == ArchKind::MiniMaxM3);
    const int64_t n_rot = d.rope_dim;
    const int64_t hd_k  = is_gqa_msa ? d.head_dim_k : w4.hd_k_mla;
    const int64_t hd_v  = is_gqa_msa ? d.head_dim_v : w4.hd_v_mla;
    if (hd_k <= 0 || hd_v <= 0 || n_rot <= 0 || (n_rot % 2) != 0 || n_rot > hd_k) {
        return fail_arch(a + " invalid MLA/attention head dims");
    }
    if (!is_gqa_msa && !is_raw_mla) {
        if (w4.kv_lora_rank <= 0 || (hd_k - n_rot) < 1) {
            return fail_arch(a + " requires positive kv_lora_rank and key_length_mla > rope_dim");
        }
    }
    if (d.moe.enabled) {
        const int64_t n_sh = model.kv_i64(a + ".expert_shared_count").value_or(0);
        if (n_sh < 0) { return fail_arch(a + " invalid expert_shared_count"); }
        if (n_sh > 0 && meta.expert_shared_ffn_length <= 0) {
            d.moe.n_expert_shared = n_sh;
            d.moe.n_ff_shexp      = d.moe.n_ff_exp * n_sh;
        }
    }

    // Validate global tensors.
    bool present = false;
    int32_t dt = -1;
    auto r = check_tensor_2d(model, "token_embd.weight", d.n_embd, d.n_vocab,
                             true, present, d.token_embd_dtype, d.tensor_dtype_counts);
    if (!r) { return r; }
    r = check_tensor_1d(model, "output_norm.weight", d.n_embd, true, true, present, d.tensor_dtype_counts);
    if (!r) { return r; }
    bool has_out = false;
    r = check_tensor_2d(model, "output.weight", d.n_embd, d.n_vocab,
                        false, has_out, d.output_dtype, d.tensor_dtype_counts);
    if (!r) { return r; }
    if (!has_out) {
        d.tie_word_embeddings = true;
        d.output_dtype = d.token_embd_dtype;
    }
    if (w4.use_ihc || w4.use_mhc) {
        const int64_t hc = w4.hc_mult;
        const bool req_head = (d.kind == ArchKind::DeepSeek4 || w4.use_ihc);
        r = check_tensor_2d(model, "output_hc_fn.weight", hc * d.n_embd, hc,
                            req_head, present, dt, d.tensor_dtype_counts);
        if (!r) { return r; }
        if (present) {
            r = check_tensor_1d(model, "output_hc_base.weight", hc, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, "output_hc_scale.weight", 1, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
        }
    }

    // Validate optional Engram table when any layer declares engram_kv.
    bool any_engram = false;
    for (uint8_t f : w4.is_ple_layer) { any_engram = any_engram || (f != 0); }
    if (any_engram) {
        if (w4.ple_ngram_size < 2 || w4.ple_n_heads <= 0 || w4.ple_head_dim <= 0) {
            return fail_arch(a + " engram layers require valid ple.ngram_size/n_heads/head_dim");
        }
        if (w4.engram_token_map.empty() || w4.engram_pad_id < 0 ||
            w4.engram_pad_id >= static_cast<int32_t>(w4.engram_token_map.size())) {
            return fail_arch(a + " engram layers require valid engram.token_map and pad_token_id");
        }
        if (!model.find_tensor("per_layer_token_embd.weight") &&
            !model.find_tensor("engram_embd.weight")) {
            return fail_arch(a + " missing required per_layer_token_embd.weight / engram_embd.weight for Engram PLE");
        }
    }

    // Validate KV/indexer source links strictly fail-closed.
    for (int64_t il = 0; il < d.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        if (auto kvs = read_i64_arr_or_empty(model, a + ".attention.kv_source_layers"); !kvs.empty()) {
            if (static_cast<int64_t>(kvs.size()) != d.n_layers) {
                return fail_arch(a + ".attention.kv_source_layers length mismatch vs block_count");
            }
            if (kvs[i] >= il) {
                return fail_arch(a + " invalid kv_source_layers entry >= layer index at layer " + std::to_string(il));
            }
        }
    }

    d.layer_biases.resize(static_cast<size_t>(d.n_layers));
    for (int64_t il = 0; il < d.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bf = d.layer_biases[i];
        const int64_t nh_l  = d.head_at(il);
        const int64_t hkv_l = d.head_kv_at(il);
        if (nh_l <= 0) { return fail_arch(a + " invalid head_count at layer " + std::to_string(il)); }

        if (w4.use_ihc || w4.use_mhc) {
            const int64_t hc = w4.hc_mult;
            const int64_t mix_dim = w4.use_mhc ? (2 + hc) * hc : 2 * hc;
            const int64_t sc_dim  = w4.use_mhc ? 3 : 2;
            r = check_tensor_2d(model, p + "hc_attn_fn.weight", hc * d.n_embd, mix_dim, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "hc_attn_base.weight", mix_dim, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "hc_attn_scale.weight", sc_dim, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "hc_ffn_fn.weight", hc * d.n_embd, mix_dim, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "hc_ffn_base.weight", mix_dim, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "hc_ffn_scale.weight", sc_dim, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
        }

        r = check_tensor_1d(model, p + "attn_norm.weight", d.n_embd, true, true, bf.has_attn_norm, d.tensor_dtype_counts);
        if (!r) { return r; }

        if (w4.is_kda_layer[i]) {
            const int64_t kda_hd = model.kv_i64(a + ".kda.head_dim").value_or(hd_k);
            const int64_t d_in = nh_l * kda_hd;
            r = check_tensor_2d(model, p + "attn_q.weight", d.n_embd, d_in, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "attn_k.weight", d.n_embd, d_in, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "attn_v.weight", d.n_embd, d_in, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "attn_output.weight", d_in, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (!model.find_tensor(p + "ssm_f_a.weight") || !model.find_tensor(p + "ssm_beta.weight") ||
                !model.find_tensor(p + "ssm_a") || !model.find_tensor(p + "ssm_conv1d_q.weight") ||
                !model.find_tensor(p + "ssm_conv1d_k.weight") || !model.find_tensor(p + "ssm_conv1d_v.weight") ||
                !model.find_tensor(p + "ssm_norm.weight")) {
                return fail_arch(a + " missing required KDA linear attention tensors at layer " + std::to_string(il));
            }
        } else if (is_gqa_msa) {
            if (hkv_l <= 0 || (nh_l % hkv_l) != 0) {
                return fail_arch(a + " invalid GQA head counts at layer " + std::to_string(il));
            }
            r = check_tensor_2d(model, p + "attn_q.weight", d.n_embd, nh_l * hd_k, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "attn_k.weight", d.n_embd, hkv_l * hd_k, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "attn_v.weight", d.n_embd, hkv_l * hd_v, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "attn_output.weight", nh_l * hd_v, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
        } else if (is_raw_mla) {
            if (w4.q_lora_rank > 0) {
                r = check_tensor_2d(model, p + "attn_q_a.weight", d.n_embd, w4.q_lora_rank, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "attn_q_a_norm.weight", w4.q_lora_rank, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "attn_q_b.weight", w4.q_lora_rank, nh_l * hd_k, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            } else {
                r = check_tensor_2d(model, p + "attn_q.weight", d.n_embd, nh_l * hd_k, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            if (w4.kv_source_layer[i] < 0) {
                r = check_tensor_2d(model, p + "attn_kv.weight", d.n_embd, hd_k, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "attn_kv_a_norm.weight", hd_k, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            if (model.find_tensor(p + "attn_output_a.weight") != nullptr) {
                const int64_t og = w4.o_group_count;
                r = check_tensor_3d(model, p + "attn_output_a.weight", (nh_l * hd_v) / og, w4.o_lora_rank, og, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "attn_output_b.weight", og * w4.o_lora_rank, d.n_embd, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            } else {
                r = check_tensor_2d(model, p + "attn_output.weight", nh_l * hd_v, d.n_embd, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
        } else {
            // Absorbed MLA family (deepseek32, glm-dsa, glm5-next full, bailingmoe3 full, mistral-large4, hy_v4, hy_v4_flash).
            if (w4.q_lora_rank > 0 && model.find_tensor(p + "attn_q_a.weight") != nullptr) {
                r = check_tensor_2d(model, p + "attn_q_a.weight", d.n_embd, w4.q_lora_rank, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "attn_q_a_norm.weight", w4.q_lora_rank, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_2d(model, p + "attn_q_b.weight", w4.q_lora_rank, nh_l * hd_k, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            } else {
                r = check_tensor_2d(model, p + "attn_q.weight", d.n_embd, nh_l * hd_k, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            if (w4.kv_source_layer[i] < 0) {
                r = check_tensor_2d(model, p + "attn_kv_a_mqa.weight", d.n_embd, w4.kv_lora_rank + n_rot, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = check_tensor_1d(model, p + "attn_kv_a_norm.weight", w4.kv_lora_rank, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            const int64_t n_nope = hd_k - n_rot;
            r = check_tensor_3d(model, p + "attn_k_b.weight", n_nope, w4.kv_lora_rank, nh_l, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_3d(model, p + "attn_v_b.weight", w4.kv_lora_rank, hd_v, nh_l, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "attn_output.weight", nh_l * hd_v, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (d.kind == ArchKind::HyV4 || d.kind == ArchKind::HyV4Flash) {
                r = check_tensor_2d(model, p + "attn_gate.weight", d.n_embd, nh_l * hd_v, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            } else if (d.kind == ArchKind::BailingMoe3) {
                r = check_tensor_2d(model, p + "attn_gate.weight", d.n_embd, nh_l, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
        }

        if (w4.is_indexer_full[i] && w4.idx_top_k > 0 && !is_gqa_msa) {
            if (w4.idx_n_head <= 0 || w4.idx_head_size <= 0) {
                return fail_arch(a + " indexer requires positive head_count and key_length");
            }
            r = check_tensor_2d(model, p + "indexer.attn_k.weight", d.n_embd, w4.idx_head_size, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_2d(model, p + "indexer.proj.weight", d.n_embd, w4.idx_n_head, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = check_tensor_1d(model, p + "indexer.k_norm.weight", w4.idx_head_size, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (!model.find_tensor(p + "indexer.attn_q_b.weight") && !model.find_tensor(p + "indexer.q_proj.weight")) {
                return fail_arch(a + " missing indexer.attn_q_b.weight / indexer.q_proj.weight at layer " + std::to_string(il));
            }
        }

        r = check_tensor_1d(model, p + "ffn_norm.weight", d.n_embd, true, true, bf.has_ffn_norm, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = validate_moe_layer(model, d, w4, il, p);
        if (!r) { return r; }
    }

    d.kv_source_layer = w4.kv_source_layer;
    d.is_swa_layer    = w4.is_swa_layer;
    d.any_swa_layer   = false;
    for (uint8_t f : w4.is_swa_layer) { if (f) { d.any_swa_layer = true; break; } }
    d.mla.present          = !is_gqa_msa;
    d.mla.kv_lora_rank     = w4.kv_lora_rank;
    d.mla.q_lora_rank      = w4.q_lora_rank;
    d.mla.key_length_mla   = hd_k;
    d.mla.value_length_mla = hd_v;
    d.mla.qk_rope_head_dim = n_rot;
    d.mla.qk_nope_head_dim = hd_k - n_rot;
    return {true, {}};
}

MaterializeResult register_w4_dense_weights(
        const NativeGgufModel &          gguf,
        const ModelArchDesc &            arch,
        int64_t                          gpu_layers,
        bool                             offload_output,
        bool                             offload_tok,
        const W4TensorRegistrar &        reg,
        ggml_tensor *&                   tok_embd,
        ggml_tensor *&                   output_norm,
        ggml_tensor *&                   output,
        ggml_tensor *&                   ple_tok_embd,
        std::vector<Qwen2LayerWeights> & base_layers,
        Z10fW4Weights &                  w4,
        bool &                           out_tied) {
    if (arch.kind == ArchKind::GraniteSwitch) {
        return granite_switch::register_weights(
            gguf, arch, gpu_layers, offload_output, offload_tok, reg,
            tok_embd, output_norm, output, base_layers, w4, out_tied);
    }

    parse_mla_next_meta(gguf, arch, w4);
    auto opt = [&](const std::string & name, bool on_gpu, ggml_tensor *& slot) -> MaterializeResult {
        if (!gguf.find_tensor(name)) { slot = nullptr; return {true, {}}; }
        return reg(name, on_gpu, slot);
    };

    if (auto r = reg("token_embd.weight", offload_tok, tok_embd); !r) { return r; }
    if (auto r = reg("output_norm.weight", offload_output, output_norm); !r) { return r; }
    if (arch.tie_word_embeddings) { output = tok_embd; out_tied = true; }
    else { if (auto r = reg("output.weight", offload_output, output); !r) { return r; } out_tied = false; }

    if (auto r = opt("output_hc_fn.weight",    offload_output, w4.hc_head_fn);    !r) { return r; }
    if (auto r = opt("output_hc_base.weight",  offload_output, w4.hc_head_base);  !r) { return r; }
    if (auto r = opt("output_hc_scale.weight", offload_output, w4.hc_head_scale); !r) { return r; }
    if (auto r = opt("rope_freqs.weight",      gpu_layers > 0, w4.rope_freqs);    !r) { return r; }
    // G1/G8 fix: leave per_layer_token_embd.weight / engram_embd.weight unbound here so
    // zwaan_weight_loader.cpp applies should_defer_ple_binding() uniformly to W4 Engram models.
    ple_tok_embd = nullptr;

    base_layers.resize(static_cast<size_t>(arch.n_layers));
    w4.layers.resize(static_cast<size_t>(arch.n_layers));
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool lgpu = (gpu_layers > 0 && il < gpu_layers);
        auto & bl = base_layers[static_cast<size_t>(il)];
        auto & wl = w4.layers[static_cast<size_t>(il)];
        bl.on_gpu = lgpu;

        if (auto r = opt(p + "hc_attn_fn.weight",    lgpu, wl.hc_attn_fn);    !r) { return r; }
        if (auto r = opt(p + "hc_attn_base.weight",  lgpu, wl.hc_attn_base);  !r) { return r; }
        if (auto r = opt(p + "hc_attn_scale.weight", lgpu, wl.hc_attn_scale); !r) { return r; }
        if (auto r = opt(p + "hc_ffn_fn.weight",     lgpu, wl.hc_ffn_fn);     !r) { return r; }
        if (auto r = opt(p + "hc_ffn_base.weight",   lgpu, wl.hc_ffn_base);   !r) { return r; }
        if (auto r = opt(p + "hc_ffn_scale.weight",  lgpu, wl.hc_ffn_scale);  !r) { return r; }

        if (auto r = reg(p + "attn_norm.weight",     lgpu, bl.attn_norm);     !r) { return r; }
        if (auto r = opt(p + "attn_post_norm.weight",lgpu, wl.attn_post_norm);!r) { return r; }
        if (auto r = opt(p + "attn_q_a.weight",      lgpu, wl.wq_a);          !r) { return r; }
        if (auto r = opt(p + "attn_q_a_norm.weight", lgpu, wl.wq_a_norm);     !r) { return r; }
        if (auto r = opt(p + "attn_q_b.weight",      lgpu, wl.wq_b);          !r) { return r; }
        if (auto r = opt(p + "attn_q.weight",        lgpu, wl.wq);            !r) { return r; }
        if (auto r = opt(p + "attn_k.weight",        lgpu, wl.wk);            !r) { return r; }
        if (auto r = opt(p + "attn_v.weight",        lgpu, wl.wv);            !r) { return r; }
        if (auto r = opt(p + "attn_kv.weight",       lgpu, wl.wkv);           !r) { return r; }
        if (auto r = opt(p + "attn_kv_a_mqa.weight", lgpu, wl.wkv_a_mqa);     !r) { return r; }
        if (auto r = opt(p + "attn_kv_a_norm.weight",lgpu, wl.wkv_a_norm);    !r) { return r; }
        if (auto r = opt(p + "attn_k_b.weight",      lgpu, wl.wk_b);          !r) { return r; }
        if (auto r = opt(p + "attn_v_b.weight",      lgpu, wl.wv_b);          !r) { return r; }
        if (auto r = opt(p + "attn_output.weight",   lgpu, wl.wo);            !r) { return r; }
        if (auto r = opt(p + "attn_output_a.weight", lgpu, wl.wo_a);          !r) { return r; }
        if (auto r = opt(p + "attn_output_b.weight", lgpu, wl.wo_b);          !r) { return r; }
        if (auto r = opt(p + "attn_q_norm.weight",   lgpu, wl.attn_q_norm);   !r) { return r; }
        if (auto r = opt(p + "attn_k_norm.weight",   lgpu, wl.attn_k_norm);   !r) { return r; }
        if (auto r = opt(p + "attn_gate.weight",     lgpu, wl.attn_gate);     !r) { return r; }
        if (auto r = opt(p + "attn_sinks.weight",    lgpu, wl.attn_sinks);    !r) { return r; }
        if (auto r = opt(p + "attn_ssmax.weight",    lgpu, wl.attn_ssmax_w);  !r) { return r; }
        if (auto r = opt(p + "attn_ssmax.bias",      lgpu, wl.attn_ssmax_b);  !r) { return r; }

        if (auto r = opt(p + "indexer.attn_q_b.weight", lgpu, wl.idx_q_b);    !r) { return r; }
        if (auto r = opt(p + "indexer.q_proj.weight",   lgpu, wl.idx_q_proj); !r) { return r; }
        if (auto r = opt(p + "indexer.q_norm.weight",   lgpu, wl.idx_q_norm); !r) { return r; }
        if (auto r = opt(p + "indexer.q_norm.bias",     lgpu, wl.idx_q_norm_b); !r) { return r; }
        if (auto r = opt(p + "indexer.attn_k.weight",   lgpu, wl.idx_k);      !r) { return r; }
        if (auto r = opt(p + "indexer.k_proj.weight",   lgpu, wl.idx_k);      !r) { return r; }
        if (auto r = opt(p + "indexer.k_norm.weight",   lgpu, wl.idx_k_norm); !r) { return r; }
        if (auto r = opt(p + "indexer.k_norm.bias",     lgpu, wl.idx_k_norm_b); !r) { return r; }
        if (auto r = opt(p + "indexer.proj.weight",     lgpu, wl.idx_proj);   !r) { return r; }
        if (auto r = opt(p + "indexer.ssmax.weight",    lgpu, wl.idx_ssmax_w);!r) { return r; }
        if (auto r = opt(p + "indexer.ssmax.bias",      lgpu, wl.idx_ssmax_b);!r) { return r; }
        if (auto r = opt(p + "indexer_compressor_value.weight", lgpu, wl.idx_kpool_val);  !r) { return r; }
        if (auto r = opt(p + "indexer_compressor_gate.weight",  lgpu, wl.idx_kpool_gate); !r) { return r; }
        if (auto r = opt(p + "indexer_compressor_ape.weight",   lgpu, wl.idx_kpool_ape);  !r) { return r; }
        if (auto r = opt(p + "indexer_compressor_norm.weight",  lgpu, wl.idx_comp_norm);  !r) { return r; }

        if (auto r = opt(p + "ssm_conv1d_q.weight", lgpu, wl.kda_conv_q);  !r) { return r; }
        if (auto r = opt(p + "ssm_conv1d_k.weight", lgpu, wl.kda_conv_k);  !r) { return r; }
        if (auto r = opt(p + "ssm_conv1d_v.weight", lgpu, wl.kda_conv_v);  !r) { return r; }
        if (auto r = opt(p + "ssm_f_a.weight",      lgpu, wl.kda_f_a);     !r) { return r; }
        if (auto r = opt(p + "ssm_f_b.weight",      lgpu, wl.kda_f_b);     !r) { return r; }
        if (auto r = opt(p + "ssm_beta.weight",     lgpu, wl.kda_beta);    !r) { return r; }
        if (auto r = opt(p + "ssm_a",               lgpu, wl.kda_a);       !r) { return r; }
        if (auto r = opt(p + "ssm_dt.bias",         lgpu, wl.kda_dt_bias); !r) { return r; }
        if (auto r = opt(p + "ssm_g_a.weight",      lgpu, wl.kda_g_a);     !r) { return r; }
        if (auto r = opt(p + "ssm_g_b.weight",      lgpu, wl.kda_g_b);     !r) { return r; }
        if (auto r = opt(p + "ssm_norm.weight",     lgpu, wl.kda_norm);    !r) { return r; }

        if (auto r = opt(p + "engram_kv.weight",          lgpu, wl.engram_kv);          !r) { return r; }
        if (gguf.find_tensor(p + "engram_kv_b.weight")) {
            if (auto r = opt(p + "engram_kv_b.weight",    lgpu, wl.engram_kv_b);        !r) { return r; }
        } else {
            if (auto r = opt(p + "engram_kv_b.bias",      lgpu, wl.engram_kv_b);        !r) { return r; }
        }
        if (auto r = opt(p + "engram_gate.weight",        lgpu, wl.engram_gate);        !r) { return r; }
        if (auto r = opt(p + "engram_lookup_norm.weight", lgpu, wl.engram_lookup_norm); !r) { return r; }
        if (auto r = opt(p + "engram_pre_gamma.weight",   lgpu, wl.engram_pre_gamma);   !r) { return r; }
        if (auto r = opt(p + "engram_hc_scale.weight",    lgpu, wl.engram_hc_scale);    !r) { return r; }

        if (auto r = reg(p + "ffn_norm.weight",      lgpu, bl.ffn_norm);       !r) { return r; }
        if (auto r = opt(p + "ffn_post_norm.weight", lgpu, wl.ffn_post_norm);  !r) { return r; }
        if (auto r = opt(p + "ffn_gate.weight",      lgpu, bl.ffn_gate);       !r) { return r; }
        if (auto r = opt(p + "ffn_up.weight",        lgpu, bl.ffn_up);         !r) { return r; }
        if (auto r = opt(p + "ffn_down.weight",      lgpu, bl.ffn_down);       !r) { return r; }
        if (auto r = opt(p + "ffn_gate_inp.weight",  lgpu, bl.ffn_gate_inp);   !r) { return r; }
        if (auto r = opt(p + "ffn_gate_tid2eid.weight", lgpu, wl.ffn_gate_tid2eid); !r) { return r; }
        if (auto r = opt(p + "exp_probs_b.bias",     lgpu, bl.ffn_exp_probs_b);!r) { return r; }
        if (auto r = opt(p + "ffn_routed_down.weight", lgpu, wl.ffn_routed_down); !r) { return r; }
        if (auto r = opt(p + "ffn_routed_up.weight",   lgpu, wl.ffn_routed_up);   !r) { return r; }
        if (auto r = opt(p + "ffn_gate_exps.weight", lgpu, bl.ffn_gate_exps);  !r) { return r; }
        if (auto r = opt(p + "ffn_up_exps.weight",   lgpu, bl.ffn_up_exps);    !r) { return r; }
        if (auto r = opt(p + "ffn_down_exps.weight", lgpu, bl.ffn_down_exps);  !r) { return r; }
        if (auto r = opt(p + "ffn_gate_shexp.weight",lgpu, bl.ffn_gate_shexp); !r) { return r; }
        if (auto r = opt(p + "ffn_up_shexp.weight",  lgpu, bl.ffn_up_shexp);   !r) { return r; }
        if (auto r = opt(p + "ffn_down_shexp.weight",lgpu, bl.ffn_down_shexp); !r) { return r; }
    }
    return {true, {}};
}

} // namespace zwaan::native
