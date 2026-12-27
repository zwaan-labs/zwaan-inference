// Zwaan Z10-Final Hybrid/SSM/RWKV Weight Binding & Recurrent Store Config Helpers.
// Zero llama.cpp dependencies (pure libggml metadata + NativeGgufModel).

#include "zwaan_arch_inkling.h"
#include "zwaan_arch_kimi.h"
#include "zwaan_arch_lfm3.h"
#include "zwaan_arch_lightning.h"
#include "zwaan_hybrid_dispatch.h"
#include "zwaan_weight_loader.h"

#include <string>

namespace zwaan::native {

namespace {

MaterializeResult reg_opt(
        const NativeGgufModel &  gguf,
        const HybridRegisterFn & reg,
        const std::string &      name,
        bool                     on_gpu,
        ggml_tensor *&           slot) {
    if (!gguf.find_tensor(name)) { return {true, {}}; }
    return reg(name, on_gpu, slot);
}

MaterializeResult reg_req(
        const NativeGgufModel &  gguf,
        const HybridRegisterFn & reg,
        const std::string &      name,
        bool                     on_gpu,
        ggml_tensor *&           slot) {
    if (!gguf.find_tensor(name)) {
        return {false, "missing required tensor '" + name + "'"};
    }
    return reg(name, on_gpu, slot);
}

MaterializeResult reg_req_either(
        const NativeGgufModel &  gguf,
        const HybridRegisterFn & reg,
        const std::string &      primary,
        const std::string &      fallback,
        bool                     on_gpu,
        ggml_tensor *&           slot) {
    if (gguf.find_tensor(primary))  { return reg(primary, on_gpu, slot); }
    if (gguf.find_tensor(fallback)) { return reg(fallback, on_gpu, slot); }
    return {false, "missing required tensor '" + primary + "' (or '" + fallback + "')"};
}

MaterializeResult register_rwkv_weights(
        const NativeGgufModel &          gguf,
        const ModelArchDesc &            arch,
        int64_t                          gpu_layers,
        bool                             offload_output,
        bool                             offload_tok,
        const HybridRegisterFn &         reg,
        ggml_tensor *&                   tok_embd,
        ggml_tensor *&                   tok_norm,
        ggml_tensor *&                   tok_norm_b,
        ggml_tensor *&                   output_norm,
        ggml_tensor *&                   output_norm_b,
        ggml_tensor *&                   output,
        std::vector<Qwen2LayerWeights> & base_layers,
        Z10fHybridExtraWeights &         extra,
        bool &                           tied_output_out) {
    ArchValidationResult vr = rwkv::extract_rwkv_config(gguf, arch.kind, extra.rwkv_cfg);
    if (!vr) { return {false, vr.error}; }
    const bool is_v7         = (arch.kind == ArchKind::Rwkv7 || arch.kind == ArchKind::Arwkv7);
    const bool is_hybrid_mlp = (arch.kind == ArchKind::Rwkv6Qwen2 || arch.kind == ArchKind::Arwkv7);
    if (auto r = reg_req(gguf, reg, "token_embd.weight", offload_tok, tok_embd); !r) { return r; }
    if (!is_hybrid_mlp) {
        if (auto r = reg_req(gguf, reg, "token_embd_norm.weight", offload_tok, tok_norm); !r) { return r; }
        if (auto r = reg_opt(gguf, reg, "token_embd_norm.bias", offload_tok, tok_norm_b); !r) { return r; }
    }
    if (auto r = reg_req(gguf, reg, "output_norm.weight", offload_output, output_norm); !r) { return r; }
    if (auto r = reg_opt(gguf, reg, "output_norm.bias", offload_output, output_norm_b); !r) { return r; }
    if (arch.tie_word_embeddings || !gguf.find_tensor("output.weight")) {
        output = tok_embd;
        tied_output_out = true;
    } else if (auto r = reg_req(gguf, reg, "output.weight", offload_output, output); !r) {
        return r;
    }

    base_layers.resize(static_cast<size_t>(arch.n_layers));
    extra.layers.resize(static_cast<size_t>(arch.n_layers));
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const bool lgpu = (il < gpu_layers);
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bw = base_layers[i];
        auto & ew = extra.layers[i];

        if (auto r = reg_req(gguf, reg, p + "attn_norm.weight", lgpu, bw.attn_norm); !r) { return r; }
        if (auto r = reg_opt(gguf, reg, p + "attn_norm.bias", lgpu, bw.attn_norm_b); !r) { return r; }
        if (is_hybrid_mlp) {
            if (auto r = reg_req(gguf, reg, p + "ffn_norm.weight", lgpu, bw.ffn_norm); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_norm.bias", lgpu, bw.ffn_norm_b); !r) { return r; }
        } else {
            // Upstream rwkv6.cpp:52-53 / rwkv7.cpp:73-74 use blk.%d.attn_norm_2.{weight,bias}.
            if (auto r = reg_req_either(gguf, reg, p + "attn_norm_2.weight", p + "ffn_norm.weight", lgpu, bw.ffn_norm); !r) { return r; }
            if (auto r = reg_req_either(gguf, reg, p + "attn_norm_2.bias", p + "ffn_norm.bias", lgpu, bw.ffn_norm_b); !r) { return r; }
        }

        if (auto r = reg_req(gguf, reg, p + "time_mix_key.weight", lgpu, ew.tm_key); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "time_mix_value.weight", lgpu, ew.tm_value); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "time_mix_receptance.weight", lgpu, ew.tm_receptance); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "time_mix_output.weight", lgpu, ew.tm_output); !r) { return r; }
        if (auto r = reg_opt(gguf, reg, p + "time_mix_ln.weight", lgpu, ew.tm_ln); !r) { return r; }
        if (auto r = reg_opt(gguf, reg, p + "time_mix_ln.bias", lgpu, ew.tm_ln_b); !r) { return r; }

        if (is_hybrid_mlp) {
            if (auto r = reg_req(gguf, reg, p + "ffn_gate.weight", lgpu, bw.ffn_gate); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_up.weight", lgpu, bw.ffn_up); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down.weight", lgpu, bw.ffn_down); !r) { return r; }
        } else {
            if (auto r = reg_req(gguf, reg, p + "channel_mix_lerp_k.weight", lgpu, ew.cm_lerp_k); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "channel_mix_key.weight", lgpu, ew.cm_key); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "channel_mix_value.weight", lgpu, ew.cm_value); !r) { return r; }
        }

        if (is_v7) {
            if (auto r = reg_req(gguf, reg, p + "time_mix_lerp_fused.weight", lgpu, ew.tm_lerp_fused); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_w0.weight", lgpu, ew.tm_w0); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_w1.weight", lgpu, ew.tm_w1); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_w2.weight", lgpu, ew.tm_w2); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_a0.weight", lgpu, ew.tm_a0); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_a1.weight", lgpu, ew.tm_a1); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_a2.weight", lgpu, ew.tm_a2); !r) { return r; }
            if (il > 0) {
                if (auto r = reg_req(gguf, reg, p + "time_mix_v0.weight", lgpu, ew.tm_v0); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "time_mix_v1.weight", lgpu, ew.tm_v1); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "time_mix_v2.weight", lgpu, ew.tm_v2); !r) { return r; }
            }
            if (auto r = reg_opt(gguf, reg, p + "time_mix_g1.weight", lgpu, ew.tm_g1); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "time_mix_g2.weight", lgpu, ew.tm_g2); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_k_k.weight", lgpu, ew.tm_k_k); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_k_a.weight", lgpu, ew.tm_k_a); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_r_k.weight", lgpu, ew.tm_r_k); !r) { return r; }
            if (!is_hybrid_mlp && (!ew.tm_ln || !ew.tm_ln_b)) {
                return {false, "rwkv7 missing required time_mix_ln.{weight,bias} at layer " + std::to_string(il)};
            }
        } else {
            if (auto r = reg_req(gguf, reg, p + "time_mix_lerp_x.weight", lgpu, ew.tm_lerp_x); !r) { return r; }
            if (gguf.find_tensor(p + "time_mix_lerp_fused.weight")) {
                if (auto r = reg_req(gguf, reg, p + "time_mix_lerp_fused.weight", lgpu, ew.tm_lerp_fused); !r) { return r; }
            } else {
                if (auto r = reg_req(gguf, reg, p + "time_mix_lerp_w.weight", lgpu, ew.tm_lerp_w); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "time_mix_lerp_k.weight", lgpu, ew.tm_lerp_k); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "time_mix_lerp_v.weight", lgpu, ew.tm_lerp_v); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "time_mix_lerp_r.weight", lgpu, ew.tm_lerp_r); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "time_mix_lerp_g.weight", lgpu, ew.tm_lerp_g); !r) { return r; }
            }
            if (auto r = reg_req(gguf, reg, p + "time_mix_w1.weight", lgpu, ew.tm_w1); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_w2.weight", lgpu, ew.tm_w2); !r) { return r; }
            if (is_hybrid_mlp) {
                if (auto r = reg_opt(gguf, reg, p + "time_mix_first.weight", lgpu, ew.tm_first); !r) { return r; }
            } else {
                if (auto r = reg_req(gguf, reg, p + "time_mix_first.weight", lgpu, ew.tm_first); !r) { return r; }
            }
            if (auto r = reg_req(gguf, reg, p + "time_mix_decay.weight", lgpu, ew.tm_decay); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_decay_w1.weight", lgpu, ew.tm_decay_w1); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_decay_w2.weight", lgpu, ew.tm_decay_w2); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "time_mix_gate.weight", lgpu, ew.tm_gate); !r) { return r; }
            if (!is_hybrid_mlp) {
                if (auto r = reg_req(gguf, reg, p + "channel_mix_lerp_r.weight", lgpu, ew.cm_lerp_r); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "channel_mix_receptance.weight", lgpu, ew.cm_receptance); !r) { return r; }
                if (!ew.tm_ln || !ew.tm_ln_b) {
                    return {false, "rwkv6 missing required time_mix_ln.{weight,bias} at layer " + std::to_string(il)};
                }
            }
        }
    }
    return {true, {}};
}

} // namespace

MaterializeResult register_z10f_hybrid_weights(
        const NativeGgufModel &          gguf,
        const ModelArchDesc &            arch,
        int64_t                          gpu_layers,
        bool                             offload_output,
        bool                             offload_tok,
        const HybridRegisterFn &         reg,
        ggml_tensor *&                   tok_embd,
        ggml_tensor *&                   tok_norm,
        ggml_tensor *&                   tok_norm_b,
        ggml_tensor *&                   output_norm,
        ggml_tensor *&                   output_norm_b,
        ggml_tensor *&                   output,
        std::vector<Qwen2LayerWeights> & base_layers,
        Z10fHybridExtraWeights &         extra,
        bool &                           tied_output_out) {
    tied_output_out = false;
    if (is_z10f_rwkv_arch(arch.kind)) {
        return register_rwkv_weights(
            gguf, arch, gpu_layers, offload_output, offload_tok, reg,
            tok_embd, tok_norm, tok_norm_b, output_norm, output_norm_b,
            output, base_layers, extra, tied_output_out);
    }
    if (arch.kind == ArchKind::Inkling2 || arch.kind == ArchKind::Inkling2Loop) {
        return inkling::register_inkling_weights(
            gguf, arch, gpu_layers, offload_output, offload_tok, reg,
            tok_embd, tok_norm, output_norm, output, base_layers, extra, tied_output_out);
    }
    if (arch.kind == ArchKind::Lfm3) {
        return lfm3::register_lfm3_weights(
            gguf, arch, gpu_layers, offload_output, offload_tok, reg,
            tok_embd, output_norm, output, base_layers, extra, tied_output_out);
    }
    if (arch.kind == ArchKind::KimiLinear || arch.kind == ArchKind::KimiK3 || arch.kind == ArchKind::KimiK31) {
        return kimi::register_kimi_weights(
            gguf, arch, gpu_layers, offload_output, offload_tok, reg,
            tok_embd, output_norm, output, base_layers, extra, tied_output_out);
    }
    if (arch.kind == ArchKind::MiniMax01 || arch.kind == ArchKind::MiniMaxM1) {
        return lightning::register_lightning_weights(
            gguf, arch, gpu_layers, offload_output, offload_tok, reg,
            tok_embd, output_norm, output, base_layers, extra, tied_output_out);
    }

    if (arch.kind == ArchKind::BitNet) {
        if (gpu_layers > 0 || offload_output || offload_tok) {
            return {false, "bitnet TQ1_0/TQ2_0 requires CPU execution (n_gpu_layers=0); pinned ggml-cuda 1579b02 lacks ternary matmul kernels"};
        }
        const std::string & ba = gguf.metadata().architecture;
        const bool default_relu_sqr = (ba == "bitnet-b1.58");
        extra.bitnet_relu_sqr = gguf.kv_bool(ba + ".use_relu_sqr")
            .value_or(gguf.kv_bool("bitnet.use_relu_sqr").value_or(default_relu_sqr));
        if (auto r = reg_req(gguf, reg, "token_embd.weight", false, tok_embd); !r) { return r; }
        if (auto r = reg_req(gguf, reg, "output_norm.weight", false, output_norm); !r) { return r; }
        if (arch.tie_word_embeddings || !gguf.find_tensor("output.weight")) {
            output = tok_embd;
            tied_output_out = true;
        } else if (auto r = reg_req(gguf, reg, "output.weight", false, output); !r) {
            return r;
        }
        base_layers.resize(static_cast<size_t>(arch.n_layers));
        extra.layers.resize(static_cast<size_t>(arch.n_layers));
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            const size_t i = static_cast<size_t>(il);
            const std::string p = "blk." + std::to_string(il) + ".";
            auto & bw = base_layers[i];
            auto & ew = extra.layers[i];
            if (auto r = reg_req(gguf, reg, p + "attn_norm.weight", false, bw.attn_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_sub_norm.weight", false, ew.attn_sub_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_q.weight", false, bw.wq); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_k.weight", false, bw.wk); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_v.weight", false, bw.wv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_output.weight", false, bw.wo); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "attn_output.bias", false, bw.bo); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_norm.weight", false, bw.ffn_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_sub_norm.weight", false, ew.ffn_sub_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_gate.weight", false, bw.ffn_gate); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_up.weight", false, bw.ffn_up); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down.weight", false, bw.ffn_down); !r) { return r; }
        }
        return {true, {}};
    }

    if (arch.kind == ArchKind::Plamo2) {
        ArchValidationResult vr = ssm::extract_ssm_hybrid_config(gguf, arch.kind, extra.ssm_cfg);
        if (!vr) { return {false, vr.error}; }
        if (auto r = reg_req(gguf, reg, "token_embd.weight", offload_tok, tok_embd); !r) { return r; }
        if (auto r = reg_req(gguf, reg, "output_norm.weight", offload_output, output_norm); !r) { return r; }
        if (arch.tie_word_embeddings || !gguf.find_tensor("output.weight")) {
            output = tok_embd;
            tied_output_out = true;
        } else if (auto r = reg_req(gguf, reg, "output.weight", offload_output, output); !r) {
            return r;
        }
        base_layers.resize(static_cast<size_t>(arch.n_layers));
        extra.layers.resize(static_cast<size_t>(arch.n_layers));
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            const size_t i = static_cast<size_t>(il);
            const bool lgpu = (il < gpu_layers);
            const std::string p = "blk." + std::to_string(il) + ".";
            auto & bw = base_layers[i];
            auto & ew = extra.layers[i];
            if (auto r = reg_req(gguf, reg, p + "attn_norm.weight", lgpu, bw.attn_norm); !r) { return r; }
            if (extra.ssm_cfg.layer_kinds[i] == ssm::HybridLayerKind::Mamba1) {
                if (auto r = reg_req(gguf, reg, p + "ssm_in.weight", lgpu, bw.ssm_in); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_conv1d.weight", lgpu, bw.ssm_conv1d); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_x.weight", lgpu, ew.ssm_x); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_dt.weight", lgpu, ew.ssm_dt_proj); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_dt.bias", lgpu, bw.ssm_dt); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_a", lgpu, bw.ssm_a); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_d", lgpu, ew.ssm_d); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_out.weight", lgpu, bw.ssm_out); !r) { return r; }
                // Upstream plamo2.cpp:78-80 omits ".weight" on ssm_{dt,b,c}_norm.
                if (auto r = reg_req_either(gguf, reg, p + "ssm_dt_norm", p + "ssm_dt_norm.weight", lgpu, ew.ssm_dt_norm); !r) { return r; }
                if (auto r = reg_req_either(gguf, reg, p + "ssm_b_norm", p + "ssm_b_norm.weight", lgpu, ew.ssm_b_norm); !r) { return r; }
                if (auto r = reg_req_either(gguf, reg, p + "ssm_c_norm", p + "ssm_c_norm.weight", lgpu, ew.ssm_c_norm); !r) { return r; }
            } else {
                if (auto r = reg_req(gguf, reg, p + "attn_qkv.weight", lgpu, bw.wqkv); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "attn_q_norm.weight", lgpu, bw.attn_q_norm); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "attn_k_norm.weight", lgpu, bw.attn_k_norm); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "attn_output.weight", lgpu, bw.wo); !r) { return r; }
            }
            // Upstream plamo2.cpp:98,102 omits ".weight" on post_attention_norm and post_ffw_norm.
            if (auto r = reg_req_either(gguf, reg, p + "post_attention_norm", p + "post_attention_norm.weight", lgpu, bw.attn_post_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_norm.weight", lgpu, bw.ffn_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_up.weight", lgpu, bw.ffn_up); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down.weight", lgpu, bw.ffn_down); !r) { return r; }
            if (auto r = reg_req_either(gguf, reg, p + "post_ffw_norm", p + "post_ffw_norm.weight", lgpu, bw.ffn_post_norm); !r) { return r; }
        }
        return {true, {}};
    }

    ArchValidationResult vr = ssm::extract_ssm_hybrid_config(gguf, arch.kind, extra.ssm_cfg);
    if (!vr) { return {false, vr.error}; }
    const bool is_lfm = (arch.kind == ArchKind::Lfm2 || arch.kind == ArchKind::Lfm2Moe);
    const bool pure_ssm = (arch.kind == ArchKind::Mamba || arch.kind == ArchKind::Mamba2);
    const bool single_sublayer = pure_ssm || arch.kind == ArchKind::NemotronH || arch.kind == ArchKind::NemotronHMoe;

    if (auto r = reg_req(gguf, reg, "token_embd.weight", offload_tok, tok_embd); !r) { return r; }
    const std::string out_norm_name = is_lfm ? "token_embd_norm.weight" : "output_norm.weight";
    if (auto r = reg_req(gguf, reg, out_norm_name, offload_output, output_norm); !r) { return r; }
    if (arch.tie_word_embeddings || !gguf.find_tensor("output.weight")) {
        output = tok_embd;
        tied_output_out = true;
    } else if (auto r = reg_req(gguf, reg, "output.weight", offload_output, output); !r) {
        return r;
    }

    base_layers.resize(static_cast<size_t>(arch.n_layers));
    extra.layers.resize(static_cast<size_t>(arch.n_layers));
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const bool lgpu = (il < gpu_layers);
        const std::string p = "blk." + std::to_string(il) + ".";
        const auto lk = extra.ssm_cfg.layer_kinds[i];
        auto & bw = base_layers[i];
        auto & ew = extra.layers[i];

        if (auto r = reg_req(gguf, reg, p + "attn_norm.weight", lgpu, bw.attn_norm); !r) { return r; }

        if (lk == ssm::HybridLayerKind::Mamba1) {
            if (auto r = reg_req(gguf, reg, p + "ssm_in.weight", lgpu, bw.ssm_in); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_conv1d.weight", lgpu, bw.ssm_conv1d); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ssm_conv1d.bias", lgpu, ew.ssm_conv1d_b); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_x.weight", lgpu, ew.ssm_x); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_dt.weight", lgpu, ew.ssm_dt_proj); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_dt.bias", lgpu, bw.ssm_dt); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_a", lgpu, bw.ssm_a); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_d", lgpu, ew.ssm_d); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_out.weight", lgpu, bw.ssm_out); !r) { return r; }
            if (extra.ssm_cfg.ssm_dt_b_c_rms) {
                if (auto r = reg_req(gguf, reg, p + "ssm_dt_norm.weight", lgpu, ew.ssm_dt_norm); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_b_norm.weight", lgpu, ew.ssm_b_norm); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_c_norm.weight", lgpu, ew.ssm_c_norm); !r) { return r; }
            } else {
                if (auto r = reg_opt(gguf, reg, p + "ssm_dt_norm.weight", lgpu, ew.ssm_dt_norm); !r) { return r; }
                if (auto r = reg_opt(gguf, reg, p + "ssm_b_norm.weight", lgpu, ew.ssm_b_norm); !r) { return r; }
                if (auto r = reg_opt(gguf, reg, p + "ssm_c_norm.weight", lgpu, ew.ssm_c_norm); !r) { return r; }
            }
        } else if (lk == ssm::HybridLayerKind::Mamba2 || lk == ssm::HybridLayerKind::ParallelAttnMamba2) {
            if (auto r = reg_req(gguf, reg, p + "ssm_in.weight", lgpu, bw.ssm_in); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_conv1d.weight", lgpu, bw.ssm_conv1d); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ssm_conv1d.bias", lgpu, ew.ssm_conv1d_b); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_dt.bias", lgpu, bw.ssm_dt); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_a", lgpu, bw.ssm_a); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_d", lgpu, ew.ssm_d); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ssm_norm.weight", lgpu, bw.ssm_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_out.weight", lgpu, bw.ssm_out); !r) { return r; }
        } else if (lk == ssm::HybridLayerKind::ShortConv) {
            if (auto r = reg_req(gguf, reg, p + "shortconv.conv.weight", lgpu, ew.shortconv_conv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "shortconv.in_proj.weight", lgpu, ew.shortconv_in_proj); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "shortconv.out_proj.weight", lgpu, ew.shortconv_out_proj); !r) { return r; }
        }

        if (lk == ssm::HybridLayerKind::Attention || lk == ssm::HybridLayerKind::ParallelAttnMamba2) {
            if (auto r = reg_req(gguf, reg, p + "attn_q.weight", lgpu, bw.wq); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_k.weight", lgpu, bw.wk); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_v.weight", lgpu, bw.wv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_output.weight", lgpu, bw.wo); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "attn_q.bias", lgpu, bw.bq); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "attn_k.bias", lgpu, bw.bk); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "attn_v.bias", lgpu, bw.bv); !r) { return r; }
            if (arch.kind != ArchKind::FalconH1) {
                if (auto r = reg_opt(gguf, reg, p + "attn_output.bias", lgpu, bw.bo); !r) { return r; }
            }
            if (extra.ssm_cfg.use_qk_norm) {
                if (auto r = reg_req(gguf, reg, p + "attn_q_norm.weight", lgpu, bw.attn_q_norm); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "attn_k_norm.weight", lgpu, bw.attn_k_norm); !r) { return r; }
            }
        }

        const bool need_ffn = (!single_sublayer || lk == ssm::HybridLayerKind::FfnOnly);
        if (!need_ffn) { continue; }
        if (!single_sublayer) {
            if (arch.kind == ArchKind::FalconH1) {
                // Upstream falcon-h1.cpp:96 uses suffixless blk.%d.ffn_norm.
                if (auto r = reg_req_either(gguf, reg, p + "ffn_norm", p + "ffn_norm.weight", lgpu, bw.ffn_norm); !r) { return r; }
            } else {
                if (auto r = reg_req(gguf, reg, p + "ffn_norm.weight", lgpu, bw.ffn_norm); !r) { return r; }
            }
        }
        if (extra.ssm_cfg.is_moe_layer[i]) {
            if (auto r = reg_req(gguf, reg, p + "ffn_gate_inp.weight", lgpu, bw.ffn_gate_inp); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "exp_probs_b.bias", lgpu, bw.ffn_exp_probs_b); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_gate_exps.weight", lgpu, bw.ffn_gate_exps); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_up_exps.weight", lgpu, bw.ffn_up_exps); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down_exps.weight", lgpu, bw.ffn_down_exps); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_gate_shexp.weight", lgpu, bw.ffn_gate_shexp); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_up_shexp.weight", lgpu, bw.ffn_up_shexp); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_down_shexp.weight", lgpu, bw.ffn_down_shexp); !r) { return r; }
        } else if (extra.ssm_cfg.use_relu_sqr_ffn) {
            if (auto r = reg_req(gguf, reg, p + "ffn_up.weight", lgpu, bw.ffn_up); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_up.bias", lgpu, bw.ffn_up_b); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down.weight", lgpu, bw.ffn_down); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_down.bias", lgpu, bw.ffn_down_b); !r) { return r; }
        } else {
            if (auto r = reg_req(gguf, reg, p + "ffn_gate.weight", lgpu, bw.ffn_gate); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_gate.bias", lgpu, bw.ffn_gate_b); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_up.weight", lgpu, bw.ffn_up); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_up.bias", lgpu, bw.ffn_up_b); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down.weight", lgpu, bw.ffn_down); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_down.bias", lgpu, bw.ffn_down_b); !r) { return r; }
        }
    }
    return {true, {}};
}

bool build_z10f_hybrid_store_config(
        const ModelArchDesc &         arch,
        int32_t                       n_seq_max,
        bool                          offload_to_gpu,
        bool                          enable_tx_backups,
        uint64_t                      max_checkpoint_bytes,
        uint32_t                      max_checkpoints,
        const StateCompatDescriptor & compat,
        RecurrentStoreConfig &        out_cfg,
        std::string *                 err_out,
        int32_t                       n_ctx) {
    if (arch.kind == ArchKind::Inkling2 || arch.kind == ArchKind::Inkling2Loop ||
        arch.kind == ArchKind::Lfm3 || arch.kind == ArchKind::MiniMax01 ||
        arch.kind == ArchKind::MiniMaxM1 || arch.kind == ArchKind::KimiK3 ||
        arch.kind == ArchKind::KimiK31 || arch.kind == ArchKind::KimiLinear) {
        out_cfg = RecurrentStoreConfig{};
        out_cfg.schema            = arch.recurrent;
        out_cfg.n_seq_max         = n_seq_max;
        out_cfg.n_ctx             = n_ctx;
        out_cfg.offload_to_gpu    = offload_to_gpu;
        out_cfg.enable_tx_backups = enable_tx_backups;
        out_cfg.layers.resize(static_cast<size_t>(arch.n_layers));
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            auto & ls = out_cfg.layers[static_cast<size_t>(il)];
            ls.layer_idx = static_cast<int32_t>(il);
            const bool is_recr = (arch.hybrid.is_recurrent_layer[static_cast<size_t>(il)] != 0);
            if (arch.kind == ArchKind::Inkling2 || arch.kind == ArchKind::Inkling2Loop) {
                ls.is_recurrent  = true;
                ls.conv_cols     = static_cast<int64_t>(arch.recurrent.shortconv_l_cache - 1);
                ls.conv_channels = static_cast<int64_t>(arch.recurrent.inner_size);
            } else if (arch.kind == ArchKind::Lfm3 && is_recr) {
                ls.is_recurrent  = true;
                ls.conv_cols     = static_cast<int64_t>(arch.recurrent.shortconv_l_cache - 1);
                ls.conv_channels = arch.n_embd;
            } else if ((arch.kind == ArchKind::MiniMax01 || arch.kind == ArchKind::MiniMaxM1) && is_recr) {
                ls.is_recurrent = true;
                ls.ssm_elems    = arch.head_dim_k * arch.head_dim_k * arch.n_head;
            } else if (arch.kind == ArchKind::KimiLinear || arch.kind == ArchKind::KimiK3 || arch.kind == ArchKind::KimiK31) {
                if (is_recr) {
                    const int64_t hd = static_cast<int64_t>(arch.recurrent.state_size);
                    ls.is_recurrent  = true;
                    ls.conv_cols     = static_cast<int64_t>(arch.recurrent.conv_kernel - 1);
                    ls.conv_channels = 3 * hd * arch.n_head;
                    ls.ssm_elems     = hd * hd * arch.n_head;
                }
            }
        }
    } else if (!ssm::build_recurrent_store_config(arch, n_seq_max, offload_to_gpu, enable_tx_backups, out_cfg, err_out)) {
        return false;
    }
    out_cfg.max_checkpoint_bytes = max_checkpoint_bytes;
    out_cfg.max_checkpoints      = max_checkpoints;
    out_cfg.compat               = compat;
    return true;
}

} // namespace zwaan::native
