// Zwaan GraniteSwitch Native Adapter-Switched Transformer Support.
// Zero llama.cpp dependencies (pure libggml compute ops).
// Grounded in llama.cpp v240 src/models/granite-switch.cpp.

#include "zwaan_arch_granite_switch.h"
#include "zwaan_arch_ops.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace zwaan::native::granite_switch {

namespace {

bool read_i32_array(
        const NativeGgufModel & model,
        const std::string &     key,
        std::vector<int32_t> &  out,
        std::string &           err) {
    out.clear();
    if (auto arr = model.kv_i64_array(key)) {
        out.reserve(arr->size());
        for (int64_t v : *arr) {
            if (v < 0 || v > INT32_MAX) {
                err = "graniteswitch metadata key '" + key + "' contains out-of-range token id";
                return false;
            }
            out.push_back(static_cast<int32_t>(v));
        }
        return true;
    }
    err = "graniteswitch missing required int array metadata key '" + key + "'";
    return false;
}

ggml_tensor * build_switched_lora_mm(
        ggml_context * ctx,
        ggml_tensor *  base_proj,
        ggml_tensor *  x,
        ggml_tensor *  lora_a,
        ggml_tensor *  lora_b,
        ggml_tensor *  adapter_ids) {
    ggml_tensor * base = base_proj;
    // x: [in, nt], adapter_ids: [1, nt] I32
    ggml_tensor * x_id  = ggml_reshape_3d(ctx, x, x->ne[0], 1, x->ne[1]);
    ggml_tensor * mid   = ggml_mul_mat_id(ctx, lora_a, x_id, adapter_ids); // [rank, 1, nt]
    ggml_tensor * delta = ggml_mul_mat_id(ctx, lora_b, mid, adapter_ids);  // [out, 1, nt]
    delta = ggml_reshape_2d(ctx, delta, delta->ne[0], delta->ne[2]);
    return ggml_add(ctx, base, delta);
}

ggml_tensor * build_switched_proj(
        ggml_context * ctx,
        ggml_tensor *  w,
        ggml_tensor *  x,
        ggml_tensor *  lora_a,
        ggml_tensor *  lora_b,
        ggml_tensor *  adapter_ids) {
    ggml_tensor * base = ggml_mul_mat(ctx, w, x);
    return build_switched_lora_mm(ctx, base, x, lora_a, lora_b, adapter_ids);
}

} // namespace

ArchValidationResult validate_arch(const NativeGgufModel & model, ModelArchDesc & d) {
    using detail::fail_arch;
    using detail::check_tensor_1d;
    using detail::check_tensor_2d;
    using detail::check_tensor_3d;

    const ModelMetadata & meta = model.metadata();
    const std::string & a = meta.architecture;

    const int64_t n_adapters = model.kv_i64(a + ".adapter_count").value_or(0);
    const int64_t lora_rank  = model.kv_i64(a + ".adapter_lora_rank").value_or(0);
    const float router_gain  = static_cast<float>(model.kv_f64(a + ".adapter_router_gain").value_or(10000.0));
    if (n_adapters <= 0 || n_adapters > 4096) {
        return fail_arch("graniteswitch invalid adapter_count=" + std::to_string(n_adapters));
    }
    if (lora_rank <= 0 || lora_rank > 4096) {
        return fail_arch("graniteswitch invalid adapter_lora_rank=" + std::to_string(lora_rank));
    }
    if (!std::isfinite(router_gain) || router_gain <= 0.0f) {
        return fail_arch("graniteswitch invalid adapter_router_gain");
    }

    std::vector<int32_t> act_ids, sub_ids;
    std::string aerr;
    if (!read_i32_array(model, a + ".adapter_token_ids_activate", act_ids, aerr) ||
        !read_i32_array(model, a + ".adapter_token_ids_substitute", sub_ids, aerr)) {
        return fail_arch(aerr);
    }
    if (static_cast<int64_t>(act_ids.size()) != n_adapters ||
        static_cast<int64_t>(sub_ids.size()) != n_adapters) {
        return fail_arch("graniteswitch adapter token id arrays must match adapter_count=" +
                         std::to_string(n_adapters));
    }
    for (int64_t i = 0; i < n_adapters; ++i) {
        if (act_ids[static_cast<size_t>(i)] >= d.n_vocab ||
            sub_ids[static_cast<size_t>(i)] >= d.n_vocab) {
            return fail_arch("graniteswitch adapter token id out of vocab range");
        }
    }

    const int64_t n_slots = n_adapters + 1;
    const int64_t hd = d.head_dim_k;
    const int64_t q_dim = d.n_head * hd;
    const int64_t kv_dim = d.n_head_kv * hd;
    if (d.n_ff <= 0 || q_dim <= 0 || kv_dim <= 0) {
        return fail_arch("graniteswitch invalid dimensions");
    }

    bool present = false;
    int32_t dtype_tmp = -1;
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

    d.layer_biases.resize(static_cast<size_t>(d.n_layers));
    for (int64_t il = 0; il < d.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bf = d.layer_biases[static_cast<size_t>(il)];
        bf.has_kv = true;
        r = check_tensor_1d(model, p + "attn_norm.weight", d.n_embd, true, true, bf.has_attn_norm, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(model, p + "attn_qkv.weight", d.n_embd, q_dim + 2 * kv_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(model, p + "attn_output.weight", q_dim, d.n_embd, true, present, dtype_tmp, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_1d(model, p + "ffn_norm.weight", d.n_embd, true, true, bf.has_ffn_norm, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(model, p + "ffn_gate.weight", d.n_embd, d.n_ff, true, present, dtype_tmp, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(model, p + "ffn_up.weight", d.n_embd, d.n_ff, true, present, dtype_tmp, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = check_tensor_2d(model, p + "ffn_down.weight", d.n_ff, d.n_embd, true, present, dtype_tmp, d.tensor_dtype_counts);
        if (!r) { return r; }

        auto check_lora = [&](const char * stem, int64_t in_dim, int64_t out_dim) -> ArchValidationResult {
            auto ra = check_tensor_3d(model, p + stem + ".lora_a", in_dim, lora_rank, n_slots, true, present, d.tensor_dtype_counts);
            if (!ra) { return ra; }
            return check_tensor_3d(model, p + stem + ".lora_b", lora_rank, out_dim, n_slots, true, present, d.tensor_dtype_counts);
        };
        if (auto lr = check_lora("attn_q",      d.n_embd, q_dim);  !lr) { return lr; }
        if (auto lr = check_lora("attn_k",      d.n_embd, kv_dim); !lr) { return lr; }
        if (auto lr = check_lora("attn_v",      d.n_embd, kv_dim); !lr) { return lr; }
        if (auto lr = check_lora("attn_output", q_dim,  d.n_embd); !lr) { return lr; }
        if (auto lr = check_lora("ffn_gate",    d.n_embd, d.n_ff);   !lr) { return lr; }
        if (auto lr = check_lora("ffn_up",      d.n_embd, d.n_ff);   !lr) { return lr; }
        if (auto lr = check_lora("ffn_down",    d.n_ff,   d.n_embd); !lr) { return lr; }
    }
    d.kv_source_layer.assign(static_cast<size_t>(d.n_layers), -1);
    return {true, {}};
}

MaterializeResult register_weights(
        const NativeGgufModel &          gguf,
        const ModelArchDesc &            arch,
        int64_t                          gpu_layers,
        bool                             offload_output,
        bool                             offload_tok,
        const W4TensorRegistrar &        reg,
        ggml_tensor *&                   tok_embd,
        ggml_tensor *&                   output_norm,
        ggml_tensor *&                   output,
        std::vector<Qwen2LayerWeights> & base_layers,
        Z10fW4Weights &                  w4,
        bool &                           out_tied) {
    const std::string & a = arch.arch_name;
    w4.gs_adapter_count = gguf.kv_i64(a + ".adapter_count").value_or(0);
    w4.gs_lora_rank     = gguf.kv_i64(a + ".adapter_lora_rank").value_or(0);
    w4.gs_router_gain   = static_cast<float>(gguf.kv_f64(a + ".adapter_router_gain").value_or(10000.0));
    std::string aerr;
    if (!read_i32_array(gguf, a + ".adapter_token_ids_activate", w4.gs_activate_ids, aerr) ||
        !read_i32_array(gguf, a + ".adapter_token_ids_substitute", w4.gs_substitute_ids, aerr)) {
        return {false, aerr};
    }

    if (auto r = reg("token_embd.weight", offload_tok, tok_embd); !r) { return r; }
    if (auto r = reg("output_norm.weight", offload_output, output_norm); !r) { return r; }
    if (arch.tie_word_embeddings) {
        output = tok_embd;
        out_tied = true;
    } else {
        if (auto r = reg("output.weight", offload_output, output); !r) { return r; }
        out_tied = false;
    }

    base_layers.resize(static_cast<size_t>(arch.n_layers));
    w4.layers.resize(static_cast<size_t>(arch.n_layers));
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool lgpu = (gpu_layers > 0 && il < gpu_layers);
        auto & bl = base_layers[static_cast<size_t>(il)];
        auto & wl = w4.layers[static_cast<size_t>(il)];
        bl.on_gpu = lgpu;
        if (auto r = reg(p + "attn_norm.weight",   lgpu, bl.attn_norm); !r) { return r; }
        if (auto r = reg(p + "attn_qkv.weight",    lgpu, wl.wqkv);      !r) { return r; }
        if (auto r = reg(p + "attn_output.weight", lgpu, wl.wo);        !r) { return r; }
        if (auto r = reg(p + "ffn_norm.weight",    lgpu, bl.ffn_norm);  !r) { return r; }
        if (auto r = reg(p + "ffn_gate.weight",    lgpu, bl.ffn_gate);  !r) { return r; }
        if (auto r = reg(p + "ffn_up.weight",      lgpu, bl.ffn_up);    !r) { return r; }
        if (auto r = reg(p + "ffn_down.weight",    lgpu, bl.ffn_down);  !r) { return r; }

        if (auto r = reg(p + "attn_q.lora_a",      lgpu, wl.lora_q_a);    !r) { return r; }
        if (auto r = reg(p + "attn_q.lora_b",      lgpu, wl.lora_q_b);    !r) { return r; }
        if (auto r = reg(p + "attn_k.lora_a",      lgpu, wl.lora_k_a);    !r) { return r; }
        if (auto r = reg(p + "attn_k.lora_b",      lgpu, wl.lora_k_b);    !r) { return r; }
        if (auto r = reg(p + "attn_v.lora_a",      lgpu, wl.lora_v_a);    !r) { return r; }
        if (auto r = reg(p + "attn_v.lora_b",      lgpu, wl.lora_v_b);    !r) { return r; }
        if (auto r = reg(p + "attn_output.lora_a", lgpu, wl.lora_o_a);    !r) { return r; }
        if (auto r = reg(p + "attn_output.lora_b", lgpu, wl.lora_o_b);    !r) { return r; }
        if (auto r = reg(p + "ffn_gate.lora_a",    lgpu, wl.lora_gate_a); !r) { return r; }
        if (auto r = reg(p + "ffn_gate.lora_b",    lgpu, wl.lora_gate_b); !r) { return r; }
        if (auto r = reg(p + "ffn_up.lora_a",      lgpu, wl.lora_up_a);   !r) { return r; }
        if (auto r = reg(p + "ffn_up.lora_b",      lgpu, wl.lora_up_b);   !r) { return r; }
        if (auto r = reg(p + "ffn_down.lora_a",    lgpu, wl.lora_down_a); !r) { return r; }
        if (auto r = reg(p + "ffn_down.lora_b",    lgpu, wl.lora_down_b); !r) { return r; }
    }
    return {true, {}};
}

bool build_graph(
        ggml_context *               ctx,
        ggml_cgraph *                gf,
        const NativeWeightModel &    model,
        const Z10fW4RunnerState &    state,
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        Z10fW4GraphHandles &         out_h) {
    const auto & arch = model.arch();
    const auto * w4 = model.w4_weights();
    if (!w4 || !state.router_k() || !state.router_v() || n_tokens <= 0 || n_kv <= 0) {
        return false;
    }

    const int64_t nh = arch.n_head;
    const int64_t hkv = arch.n_head_kv;
    const int64_t hd = arch.head_dim_k;
    const int64_t q_dim = nh * hd;
    const int64_t kv_dim = hkv * hd;
    const float kq_scale = (arch.attn_scale > 0.0f) ? arch.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd)));

    out_h = Z10fW4GraphHandles{};
    out_h.inp_tokens      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out_h.inp_pos         = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out_h.inp_kv_idxs     = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    out_h.inp_mask        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tokens);
    out_h.inp_router_ksig = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
    out_h.inp_router_vval = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
    out_h.inp_router_q    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
    ggml_set_name(out_h.inp_tokens, "inp_tokens");           ggml_set_input(out_h.inp_tokens);
    ggml_set_name(out_h.inp_pos, "inp_pos");                 ggml_set_input(out_h.inp_pos);
    ggml_set_name(out_h.inp_kv_idxs, "inp_kv_idxs");         ggml_set_input(out_h.inp_kv_idxs);
    ggml_set_name(out_h.inp_mask, "KQ_mask");                ggml_set_input(out_h.inp_mask);
    ggml_set_name(out_h.inp_router_ksig, "gs_router_ksig");  ggml_set_input(out_h.inp_router_ksig);
    ggml_set_name(out_h.inp_router_vval, "gs_router_vval");  ggml_set_input(out_h.inp_router_vval);
    ggml_set_name(out_h.inp_router_q, "gs_router_q");        ggml_set_input(out_h.inp_router_q);

    // 1-head causal router attention selects active adapter slot per token position.
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, state.router_k(), out_h.inp_router_ksig, out_h.inp_kv_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, state.router_v(), out_h.inp_router_vval, out_h.inp_kv_idxs));
    ggml_tensor * rk = ggml_view_2d(ctx, state.router_k(), 1, n_kv, state.router_k()->nb[1], 0);
    ggml_tensor * rv = ggml_view_2d(ctx, state.router_v(), 1, n_kv, state.router_v()->nb[1], 0);
    ggml_tensor * r_kq = ggml_mul_mat(ctx, rk, out_h.inp_router_q); // [n_kv, nt]
    r_kq = ggml_soft_max_ext(ctx, r_kq, out_h.inp_mask, 1.0f, 0.0f);
    ggml_tensor * rv_t = ggml_cont(ctx, ggml_transpose(ctx, rv));    // [n_kv, 1]
    ggml_tensor * r_out = ggml_mul_mat(ctx, rv_t, r_kq);             // [1, nt]
    r_out = ggml_clamp(ctx, r_out, 0.0f, static_cast<float>(w4->gs_adapter_count));
    r_out = ggml_scale_bias(ctx, r_out, 1.0f, 0.5f);
    ggml_tensor * adapter_ids = ggml_cast(ctx, r_out, GGML_TYPE_I32); // [1, nt] I32

    ggml_tensor * inpL = ggml_get_rows(ctx, model.tok_embd(), out_h.inp_tokens);
    if (arch.embd_scale != 1.0f) {
        inpL = ggml_scale(ctx, inpL, arch.embd_scale);
    }

    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const auto & bl = model.layers()[i];
        const auto & wl = w4->layers[i];
        const auto & ls = state.layers()[i];
        if (!ls.k_lat || !ls.v_lat) { return false; }

        ggml_tensor * cur = ops::build_norm(ctx, inpL, bl.attn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * qkv = ggml_mul_mat(ctx, wl.wqkv, cur);

        const size_t rb_q = ggml_row_size(qkv->type, q_dim);
        const size_t rb_kv = ggml_row_size(qkv->type, kv_dim);
        ggml_tensor * q_base = ggml_cont(ctx, ggml_view_2d(ctx, qkv, q_dim, n_tokens, qkv->nb[1], 0));
        ggml_tensor * k_base = ggml_cont(ctx, ggml_view_2d(ctx, qkv, kv_dim, n_tokens, qkv->nb[1], rb_q));
        ggml_tensor * v_base = ggml_cont(ctx, ggml_view_2d(ctx, qkv, kv_dim, n_tokens, qkv->nb[1], rb_q + rb_kv));

        ggml_tensor * q = build_switched_lora_mm(ctx, q_base, cur, wl.lora_q_a, wl.lora_q_b, adapter_ids);
        ggml_tensor * k = build_switched_lora_mm(ctx, k_base, cur, wl.lora_k_a, wl.lora_k_b, adapter_ids);
        ggml_tensor * v = build_switched_lora_mm(ctx, v_base, cur, wl.lora_v_a, wl.lora_v_b, adapter_ids);

        q = ggml_reshape_3d(ctx, q, hd, nh, n_tokens);
        k = ggml_reshape_3d(ctx, k, hd, hkv, n_tokens);
        v = ggml_reshape_3d(ctx, v, hd, hkv, n_tokens);

        q = ops::build_rope(ctx, q, out_h.inp_pos, nullptr, arch.rope_mode,
                            arch.rope_dim, arch.n_ctx_train, arch.rope_freq_base,
                            arch.rope_freq_scale, nullptr, &arch.rope_scaling);
        k = ops::build_rope(ctx, k, out_h.inp_pos, nullptr, arch.rope_mode,
                            arch.rope_dim, arch.n_ctx_train, arch.rope_freq_base,
                            arch.rope_freq_scale, nullptr, &arch.rope_scaling);

        ggml_tensor * k_flat = ggml_reshape_2d(ctx, k, kv_dim, n_tokens);
        ggml_tensor * v_flat = ggml_reshape_2d(ctx, v, kv_dim, n_tokens);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, ls.k_lat, k_flat, out_h.inp_kv_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, ls.v_lat, v_flat, out_h.inp_kv_idxs));

        ggml_tensor * k_rd = ggml_view_3d(ctx, ls.k_lat, hd, hkv, n_kv, ggml_row_size(ls.k_lat->type, hd), ls.k_lat->nb[1], 0);
        ggml_tensor * v_rd = ggml_view_3d(ctx, ls.v_lat, hd, hkv, n_kv, ggml_row_size(ls.v_lat->type, hd), ls.v_lat->nb[1], 0);
        ggml_tensor * q_p = ggml_permute(ctx, q, 0, 2, 1, 3);     // [hd, nt, nh]
        ggml_tensor * k_p = ggml_permute(ctx, k_rd, 0, 2, 1, 3);  // [hd, n_kv, hkv]
        ggml_tensor * v_p = ggml_permute(ctx, v_rd, 0, 2, 1, 3);  // [hd, n_kv, hkv]
        ggml_tensor * kq  = ggml_mul_mat(ctx, k_p, q_p);          // [n_kv, nt, nh]
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx, kq, out_h.inp_mask, kq_scale, 0.0f);
        ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_p));
        ggml_tensor * ao  = ggml_permute(ctx, ggml_mul_mat(ctx, v_t, kq), 0, 2, 1, 3);
        ao = ggml_cont_2d(ctx, ao, q_dim, n_tokens);
        ao = build_switched_proj(ctx, wl.wo, ao, wl.lora_o_a, wl.lora_o_b, adapter_ids);
        if (arch.residual_scale != 1.0f) {
            ao = ggml_scale(ctx, ao, arch.residual_scale);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx, inpL, ao);

        cur = ops::build_norm(ctx, ffn_inp, bl.ffn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * gate = build_switched_proj(ctx, bl.ffn_gate, cur, wl.lora_gate_a, wl.lora_gate_b, adapter_ids);
        ggml_tensor * up   = build_switched_proj(ctx, bl.ffn_up,   cur, wl.lora_up_a,   wl.lora_up_b,   adapter_ids);
        ggml_tensor * act  = ggml_swiglu_split(ctx, gate, up);
        ggml_tensor * ffn  = build_switched_proj(ctx, bl.ffn_down, act, wl.lora_down_a, wl.lora_down_b, adapter_ids);
        if (arch.residual_scale != 1.0f) {
            ffn = ggml_scale(ctx, ffn, arch.residual_scale);
        }
        inpL = ggml_add(ctx, ffn_inp, ffn);
    }

    ggml_tensor * h = ops::build_norm(ctx, inpL, model.output_norm(), nullptr, NormKind::RmsNorm, arch.norm_eps);
    out_h.n_outputs = static_cast<int32_t>(out_ids.size());
    if (out_h.n_outputs > 0 && out_h.n_outputs < n_tokens) {
        out_h.inp_out_id = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, out_h.n_outputs);
        ggml_set_name(out_h.inp_out_id, "inp_out_ids");
        ggml_set_input(out_h.inp_out_id);
        h = ggml_get_rows(ctx, h, out_h.inp_out_id);
    }
    ggml_tensor * logits = ggml_mul_mat(ctx, model.output(), h);
    if (arch.logit_scale != 1.0f && arch.logit_scale > 0.0f) {
        logits = ggml_scale(ctx, logits, 1.0f / arch.logit_scale);
    }
    ggml_set_name(logits, "result_output");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    out_h.logits = logits;
    return true;
}

} // namespace zwaan::native::granite_switch
