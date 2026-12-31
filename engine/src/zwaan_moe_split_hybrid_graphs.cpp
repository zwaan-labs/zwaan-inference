// Zwaan Modular Hybrid MoE Split-Tier Decode Executor — Subgraph Builders (Z6.5).
//
// Zero llama.cpp dependencies (pure libggml compute + existing hybrid/qsa/ops primitives).
// Builds reusable GDN/QSA + HyperConn + blk.1 PLE-ngram + ExpertCache hit/miss subgraphs.

#include "zwaan_arch_ops.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_moe_split_hybrid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace zwaan::native {

bool is_prebound_gallocr_buft_name(const char * bname);

static bool tensor_chain_bound_h(const ggml_tensor * t) {
    if (!t || !t->data) { return false; }
    const ggml_tensor * cur = t;
    for (int hop = 0; hop < 8 && cur->view_src; ++hop) {
        if (!cur->data || (cur->view_src->buffer && !cur->buffer)) { return false; }
        cur = cur->view_src;
    }
    return cur->data != nullptr && !cur->view_src;
}

namespace {

inline void free_sg_h(ggml_context *& ctx, ggml_cgraph *& gf) {
    if (ctx) { ggml_free(ctx); ctx = nullptr; }
    gf = nullptr;
}

} // namespace

void MoESplitHybridExecutor::free_nkv_graphs() {
    free_sg_h(pre_0_.ctx, pre_0_.gf);
    for (auto & row : post_pre_) { for (auto & sg : row) { free_sg_h(sg.ctx, sg.gf); } }
    post_pre_.clear();
    built_n_kv_ = 0;
    built_qsa_n_pool_ = 0;
    built_qsa_n_new_ = 0;
    built_kv_tag_ = nullptr;
    built_recr_tag_ = nullptr;
    built_kv_fingerprint_ = 0;
    pre_moe_graphs_prebound_ = false;
}

void MoESplitHybridExecutor::free_static_subgraphs() {
    for (auto & row : branch_)        { for (auto & sg : row) { free_sg_h(sg.ctx, sg.gf); } }
    for (auto & sg : hit_experts_)    { free_sg_h(sg.ctx, sg.gf); }
    for (auto & row : hit_experts_g_) { for (auto & sg : row) { free_sg_h(sg.ctx, sg.gf); } }
    for (auto & row : cpu_miss_)      { for (auto & sg : row) { free_sg_h(sg.ctx, sg.gf); } }
    for (int m = 0; m < 3; ++m)       { free_sg_h(post_lm_[m].ctx, post_lm_[m].gf); }
    branch_.clear();
    layer_has_shared_ffn_.clear();
    layer_is_dense_.clear();
    layer_mode_.clear();
    layer_group_id_.clear();
    hit_experts_.clear();
    hit_experts_g_.clear();
    cpu_miss_.clear();
    built_arena_gen_ = 0;
    built_glm_epoch_ = 0;
    static_graphs_prebound_ = false;
    cpu_graphs_prebound_ = false;
}

void MoESplitHybridExecutor::emit_io_copy(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  node,
        ggml_tensor *  io_dst) {
    ggml_build_forward_expand(gf, ggml_cpy(ctx, node, io_dst));
}

bool MoESplitHybridExecutor::reserve_and_bind_group(
        ggml_gallocr_t                     galloc,
        ggml_backend_buffer_type_t         buft,
        const std::vector<ggml_cgraph *> & graphs,
        size_t &                           out_buf_size,
        bool *                             out_all_prebound) {
    out_buf_size = 0;
    if (out_all_prebound) { *out_all_prebound = false; }
    if (!galloc || !buft || graphs.empty()) { return false; }
    ggml_gallocr_t probe = ggml_gallocr_new(buft);
    if (!probe) { return false; }
    ggml_cgraph * max_gf = nullptr;
    size_t max_sz = 0;
    for (ggml_cgraph * gf : graphs) {
        if (!gf) { continue; }
        size_t sz = 0;
        ggml_gallocr_reserve_n_size(probe, gf, nullptr, nullptr, &sz);
        if (!max_gf || sz > max_sz) {
            max_sz = sz;
            max_gf = gf;
        }
    }
    ggml_gallocr_free(probe);
    if (!max_gf || !ggml_gallocr_reserve(galloc, max_gf)) { return false; }
    const size_t reserved_sz = ggml_gallocr_get_buffer_size(galloc, 0);
    bool all_prebound = is_prebound_gallocr_buft_name(ggml_backend_buft_name(buft));
    ggml_backend_buffer_t expected_galloc_buf = nullptr;
    std::vector<const ggml_tensor *> newly_bound;
    for (ggml_cgraph * gf : graphs) {
        if (!gf) { continue; }
        newly_bound.clear();
        if (all_prebound) {
            const int n_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);
                if (!node) { all_prebound = false; break; }
                if (!node->data && !node->view_src) { newly_bound.push_back(node); }
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    const ggml_tensor * s = node->src[j];
                    if (s && !s->data && !s->view_src) { newly_bound.push_back(s); }
                }
            }
        }
        if (!ggml_gallocr_alloc_graph(galloc, gf)) { return false; }
        if (ggml_gallocr_get_buffer_size(galloc, 0) != reserved_sz) {
            out_buf_size = ggml_gallocr_get_buffer_size(galloc, 0);
            return false;
        }
        if (all_prebound) {
            for (const ggml_tensor * t : newly_bound) {
                if (!t->data || !t->buffer) { all_prebound = false; break; }
                if (!expected_galloc_buf) { expected_galloc_buf = t->buffer; }
                else if (t->buffer != expected_galloc_buf) { all_prebound = false; break; }
            }
        }
    }
    if (all_prebound && ggml_gallocr_get_buffer_size(galloc, 0) != reserved_sz) {
        all_prebound = false;
    }
    if (all_prebound) {
        for (ggml_cgraph * gf : graphs) {
            if (!gf) { continue; }
            const int n_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes && all_prebound; ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);
                if (!tensor_chain_bound_h(node)) { all_prebound = false; break; }
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (node->src[j] && !tensor_chain_bound_h(node->src[j])) { all_prebound = false; break; }
                }
            }
        }
    }
    out_buf_size = reserved_sz;
    if (out_all_prebound) { *out_all_prebound = all_prebound; }
    return true;
}

ggml_tensor * MoESplitHybridExecutor::build_layer_post_moe(
        ggml_context * ctx,
        int32_t        il,
        int            mode,
        bool           has_mlp) {
    const auto & arch = model_->arch();
    const bool is_dense = (static_cast<size_t>(il) < layer_is_dense_.size() &&
                           layer_is_dense_[static_cast<size_t>(il)] != 0);
    ggml_tensor * cur = nullptr;
    if (is_dense) {
        cur = io_mlp_out_;
    } else {
        ggml_tensor * moe = (mode == 0) ? io_miss_sum_
                          : (mode == 1) ? io_hit_sum_
                                        : ggml_add(ctx, io_hit_sum_, io_miss_sum_);
        cur = has_mlp ? ggml_add(ctx, moe, io_mlp_out_) : moe;
    }
    if (arch.hc.enabled) {
        return hybrid::build_hc_combine(ctx, io_hc_state_, cur, io_ffn_inject_, n_embd_, hc_, il);
    }
    return ggml_add(ctx, cur, io_hc_state_);
}

ggml_tensor * MoESplitHybridExecutor::build_layer_attn_stage(
        ggml_context *              ctx,
        ggml_cgraph *               gf,
        int32_t                     layer_idx,
        ggml_tensor *               res_hc,
        ggml_tensor *               ple_emb_raw,
        ggml_tensor *               inp_pos,
        ggml_tensor *               inp_kv_idxs,
        ggml_tensor *               inp_mask,
        ggml_tensor *               inp_rs_read,
        ggml_tensor *               inp_rs_write,
        ggml_tensor *               conv_states,
        ggml_tensor *               ssm_states,
        ggml_tensor *               ple_states,
        ggml_tensor *               k_cache,
        ggml_tensor *               v_cache,
        ggml_tensor *               k_read,
        ggml_tensor *               v_read,
        ggml_tensor *               k_rot,
        ggml_tensor *               v_rot,
        ggml_tensor *               qsa_kpool_slab,
        const qsa::QsaGraphInputs * qsa_inp,
        ggml_tensor *&              out_inject,
        ggml_tensor *&              out_attn_mixed) const {
    out_inject = nullptr;
    out_attn_mixed = nullptr;
    if (!initialized_ || !model_ || !ctx || !gf || !res_hc || layer_idx < 0 || layer_idx >= plan_.n_layers) {
        return nullptr;
    }
    const auto & arch = model_->arch();
    const auto & lw = model_->layers()[static_cast<size_t>(layer_idx)];
    ggml_tensor * cur_hc = res_hc;

    // Layer-1 (or arch.is_ple_at(layer_idx)) compact PLE injection (F32 staged from host dequant; ggml_cast fallback if quantized).
    if (arch.is_ple_at(layer_idx) && ple_emb_raw && ple_states) {
        ggml_tensor * ple_emb = (ple_emb_raw->type == GGML_TYPE_F32)
            ? ple_emb_raw
            : ggml_cast(ctx, ple_emb_raw, GGML_TYPE_F32);
        if (model_->per_layer_tok_embd_scale()) {
            ple_emb = ggml_mul(ctx, ple_emb, model_->per_layer_tok_embd_scale());
        }
        ple_emb = ggml_reshape_2d(ctx, ple_emb, arch.ple_ngram.head_dim * arch.ple_ngram.n_heads, 1);
        cur_hc = hybrid::build_ple_ngram_conv(
            ctx, gf, ple_emb, cur_hc, lw, arch,
            ple_states, inp_rs_read, inp_rs_write, 1, 1, layer_idx);
    }

    ggml_tensor * attn_in = nullptr;
    if (arch.hc.enabled) {
        auto mix = hybrid::build_hc_mix(
            ctx, cur_hc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
            lw.hc_attn_inject, lw.hc_attn_down_inj,
            arch.n_embd, arch.hc.count, arch.norm_eps, layer_idx);
        attn_in = mix.mixed;
        out_inject = mix.inject;
    } else {
        attn_in = ops::build_norm(ctx, cur_hc, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps);
    }
    ggml_build_forward_expand(gf, attn_in);

    ggml_tensor * attn_out = nullptr;
    if (arch.is_recurrent_at(layer_idx)) {
        if (!conv_states || !ssm_states) { return nullptr; }
        attn_out = hybrid::build_gated_delta_net_layer(
            ctx, gf, attn_in, lw, arch, conv_states, ssm_states,
            inp_rs_read, inp_rs_write, 1, 1, layer_idx);
    } else {
        if (!k_cache || !v_cache || !k_read || !v_read) { return nullptr; }
        ggml_tensor * qsa_sel = nullptr;
        if (qsa_active_ && qsa_inp && qsa_kpool_slab && lw.indexer_q_proj) {
            qsa_sel = qsa::build_qsa_sel_mask(
                ctx, gf, attn_in, inp_pos, inp_kv_idxs, qsa_kpool_slab,
                *qsa_inp, lw, arch, use_flash_attn_, qsa_use_li_op_, qsa_use_topk_mask_op_, 1, layer_idx);
        }
        attn_out = hybrid::build_qwen_gated_attention(
            ctx, gf, attn_in, lw, arch, inp_pos, inp_kv_idxs, inp_mask,
            k_cache, v_cache, k_read, v_read, k_rot, v_rot,
            use_flash_attn_, 1, layer_idx, qsa_sel);
    }
    out_attn_mixed = attn_out;
    return cur_hc;
}

ggml_tensor * MoESplitHybridExecutor::build_head_stage(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  res_hc,
        bool           want_gpu_argmax,
        ggml_tensor *& out_argmax,
        ggml_tensor *& out_logits_sum,
        ggml_tensor ** out_normed) const {
    out_argmax = nullptr;
    out_logits_sum = nullptr;
    if (out_normed) { *out_normed = nullptr; }
    if (!initialized_ || !model_ || !ctx || !gf || !res_hc) {
        return nullptr;
    }
    const auto & arch = model_->arch();
    ggml_tensor * normed = arch.hc.enabled
        ? hybrid::build_hc_mix(
              ctx, res_hc, model_->hc_head_norm(), model_->hc_head_down(), model_->hc_head_up(),
              nullptr, nullptr, arch.n_embd, arch.hc.count, arch.norm_eps, -1).mixed
        : ops::build_norm(ctx, res_hc, model_->output_norm(), nullptr, arch.norm_kind, arch.norm_eps);
    if (out_normed) { *out_normed = normed; }
    ggml_tensor * logits = ggml_mul_mat(ctx, model_->output(), normed);
    if (model_->output_b()) {
        logits = ggml_add(ctx, logits, model_->output_b());
    }
    if (arch.final_logit_softcap > 0.0f) {
        logits = ops::build_softcap(ctx, logits, arch.final_logit_softcap);
    }
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    if (want_gpu_argmax) {
        out_argmax = ggml_argmax(ctx, logits);
        out_logits_sum = ggml_sum_rows(ctx, logits);
        ggml_set_output(out_argmax);
        ggml_set_output(out_logits_sum);
        ggml_build_forward_expand(gf, out_argmax);
        ggml_build_forward_expand(gf, out_logits_sum);
    }
    return logits;
}

ggml_tensor * MoESplitHybridExecutor::build_layer_pre_moe(
        ggml_context *            ctx,
        ggml_cgraph *             gf,
        int32_t                   il,
        ggml_tensor *             h_in,
        int32_t                   n_kv,
        const qsa::QsaKpoolPlan * qsa_plan,
        const NativeKvCache *     kv_contig,
        const PagedKvCache *      kv_paged,
        RecurrentStateStore *     recr_store) {
    const auto & arch = model_->arch();
    const auto & lw = model_->layers()[static_cast<size_t>(il)];
    ggml_tensor * mask_v = io_mask_
        ? ggml_view_4d(ctx, io_mask_, n_kv, 1, 1, 1, io_mask_->nb[1], io_mask_->nb[2], io_mask_->nb[3], 0)
        : nullptr;

    qsa::QsaGraphInputs qsa_inp{};
    const qsa::QsaGraphInputs * qsa_inp_ptr = nullptr;
    if (qsa_active_ && qsa_plan && lw.indexer_q_proj && io_qsa_pool_cells_) {
        const int32_t kp = static_cast<int32_t>(qsa_plan->kpool);
        const int32_t np = static_cast<int32_t>(qsa_plan->n_pool);
        const int32_t nn = static_cast<int32_t>(qsa_plan->n_new);
        qsa_inp.n_kv          = n_kv;
        qsa_inp.n_pool        = np;
        qsa_inp.n_new         = nn;
        qsa_inp.kpool         = kp;
        qsa_inp.n_top_pool    = std::min<int32_t>(np, static_cast<int32_t>(arch.indexer.top_k) / kp);
        qsa_inp.pool_cells    = ggml_view_1d(ctx, io_qsa_pool_cells_, np, 0);
        qsa_inp.pool_idxs     = ggml_view_2d(ctx, io_qsa_pool_idxs_, kp, np, io_qsa_pool_idxs_->nb[1], 0);
        qsa_inp.pool_mask     = ggml_view_2d(ctx, io_qsa_pool_mask_, np, 1, io_qsa_pool_mask_->nb[1], 0);
        qsa_inp.tail_idxs     = io_qsa_tail_idxs_;
        qsa_inp.new_pool_idxs = ggml_view_2d(ctx, io_qsa_new_idxs_, kp, nn, io_qsa_new_idxs_->nb[1], 0);
        qsa_inp.new_pool_flat = ggml_reshape_1d(ctx, qsa_inp.new_pool_idxs, static_cast<int64_t>(kp) * nn);
        qsa_inp.new_pool_rep  = ggml_view_1d(ctx, io_qsa_new_rep_, nn, 0);
        qsa_inp.new_pool_pos  = ggml_view_1d(ctx, io_qsa_new_pos_, 4 * nn, 0);
        qsa_inp_ptr = &qsa_inp;
    }

    ggml_tensor * k_cache = nullptr, * v_cache = nullptr, * k_read = nullptr, * v_read = nullptr;
    ggml_tensor * k_rot = nullptr, * v_rot = nullptr;
    if (!arch.is_recurrent_at(il)) {
        const KvTier tier = kv_paged ? kv_paged->default_exec_tier() : KvTier::Gpu;
        k_cache = kv_paged ? kv_paged->k_layer(il, tier) : kv_contig->k_layer(il);
        v_cache = kv_paged ? kv_paged->v_layer(il, tier) : kv_contig->v_layer(il);
        k_read  = kv_paged ? kv_paged->build_k_read_view(ctx, il, tier, n_kv) : kv_contig->build_k_read_view(ctx, il, n_kv);
        v_read  = kv_paged ? kv_paged->build_v_read_view(ctx, il, tier, n_kv) : kv_contig->build_v_read_view(ctx, il, n_kv);
        k_rot   = kv_paged ? kv_paged->k_rot_at(il) : kv_contig->k_rot_at(il);
        v_rot   = kv_paged ? kv_paged->v_rot_at(il) : kv_contig->v_rot_at(il);
    }

    ggml_tensor * attn_inj = nullptr, * attn_out = nullptr;
    ggml_tensor * cur_hc = build_layer_attn_stage(
        ctx, gf, il, h_in,
        arch.is_ple_at(il) ? io_ple_raw_ : nullptr,
        io_pos_, io_kv_idx_, mask_v, io_rs_read_, io_rs_write_,
        recr_store ? recr_store->conv_layer(il) : nullptr,
        recr_store ? recr_store->ssm_layer(il) : nullptr,
        recr_store ? recr_store->ple_conv_layer(il) : nullptr,
        k_cache, v_cache, k_read, v_read, k_rot, v_rot,
        recr_store ? recr_store->qsa_kpool_layer(il) : nullptr,
        qsa_inp_ptr, attn_inj, attn_out);
    if (!cur_hc || !attn_out) { return nullptr; }

    ggml_tensor * res_after = arch.hc.enabled
        ? hybrid::build_hc_combine(ctx, cur_hc, attn_out, attn_inj, n_embd_, hc_, il)
        : ggml_add(ctx, cur_hc, attn_out);
    emit_io_copy(ctx, gf, res_after, io_hc_state_);

    ggml_tensor * moe_in = nullptr;
    if (arch.hc.enabled) {
        auto ffn_mix = hybrid::build_hc_mix(
            ctx, res_after, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
            lw.hc_ffn_inject, lw.hc_ffn_down_inj, n_embd_, hc_, arch.norm_eps, il);
        moe_in = ffn_mix.mixed;
        emit_io_copy(ctx, gf, ffn_mix.inject, io_ffn_inject_);
    } else {
        moe_in = ops::build_norm(ctx, res_after, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
    }
    emit_io_copy(ctx, gf, moe_in, io_moe_in_);
    const bool is_dense = (static_cast<size_t>(il) < layer_is_dense_.size() &&
                           layer_is_dense_[static_cast<size_t>(il)] != 0);
    if (is_dense) {
        return res_after;
    }

    ggml_tensor * logits = ggml_mul_mat(ctx, lw.ffn_gate_inp, moe_in);
    if (lw.ffn_gate_inp_b) { logits = ggml_add(ctx, logits, lw.ffn_gate_inp_b); }
    ggml_tensor * probs = nullptr;
    switch (arch.moe.gating) {
        case MoeGatingFunc::Softmax:       probs = ggml_soft_max(ctx, logits); break;
        case MoeGatingFunc::Sigmoid:       probs = ggml_sigmoid(ctx, logits); break;
        case MoeGatingFunc::SoftmaxWeight: probs = logits; break;
        case MoeGatingFunc::SqrtSoftplus:  probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits)); break;
    }
    const int32_t k_used = plan_.n_expert_used;
    const int64_t layer_n_exp = lw.ffn_gate_inp->ne[1];
    ggml_tensor * sel = ggml_argsort_top_k(ctx, probs, k_used);
    ggml_tensor * p3 = ggml_reshape_3d(ctx, probs, 1, layer_n_exp, 1);
    ggml_tensor * w2 = ggml_reshape_2d(ctx, ggml_get_rows(ctx, p3, sel), k_used, 1);
    if (arch.moe.gating == MoeGatingFunc::SoftmaxWeight) {
        w2 = ggml_soft_max(ctx, w2);
    }
    if (arch.moe.norm_weights) {
        ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
        w2 = ggml_div(ctx, w2, ws);
    }
    if (arch.moe.weights_scale != 0.0f && arch.moe.weights_scale != 1.0f) {
        w2 = ggml_scale(ctx, w2, arch.moe.weights_scale);
    }
    emit_io_copy(ctx, gf, w2,  io_weights_);
    emit_io_copy(ctx, gf, sel, io_topk_);
    return res_after;
}

bool MoESplitHybridExecutor::build_static_subgraphs() {
    if (!cache_ || !cache_->active() || !gpu_dev_) { return false; }
    const uint32_t ng = cache_->num_groups();
    if (ng == 0) { return false; }
    const auto & arch = model_->arch();
    const int32_t n_layers = plan_.n_layers;
    const int32_t n_used = plan_.n_expert_used;
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();

    auto append_arena_experts = [&](ggml_context * ctx, ggml_cgraph * gf, const ExpertArenaTensors & ar, int32_t h) {
        ggml_tensor * cur3 = ggml_reshape_3d(ctx, io_moe_in_, n_embd_, 1, 1);
        ggml_tensor * ids  = io_hit_slots_[static_cast<size_t>(h)];
        ggml_tensor * gate = nullptr, * up = nullptr;
        if (ar.fused) {
            ggml_tensor * gu = ggml_mul_mat_id(ctx, ar.gate_up, cur3, ids);
            const int64_t n_ff = gu->ne[0] / 2;
            gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
            up   = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
        } else {
            gate = ggml_mul_mat_id(ctx, ar.gate, cur3, ids);
            up   = ggml_mul_mat_id(ctx, ar.up,   cur3, ids);
        }
        ggml_tensor * act = ops::build_gated_activation(ctx, gate, up, arch.ffn_act);
        ggml_tensor * down = ar.down_scale
            ? ggml_mul_mat_id_ext(ctx, ar.down, act, ids, ar.down_scale, nullptr)
            : ggml_mul_mat_id(ctx, ar.down, act, ids);
        down = ggml_mul(ctx, down, io_hit_weights_[static_cast<size_t>(h)]);
        ggml_tensor * out = ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], 0);
        for (int32_t j = 1; j < h; ++j) {
            out = ggml_add(ctx, out, ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], static_cast<size_t>(j) * down->nb[1]));
        }
        emit_io_copy(ctx, gf, out, io_hit_sum_);
    };

    auto append_direct_gpu_moe = [&](ggml_context * ctx, ggml_cgraph * gf, const LayerWeights & lw) {
        ggml_tensor * cur3 = ggml_reshape_3d(ctx, io_moe_in_, n_embd_, 1, 1);
        ggml_tensor * ids  = io_topk_;
        ggml_tensor * gate = nullptr, * up = nullptr;
        if (lw.ffn_gate_up_exps) {
            ggml_tensor * gu = ggml_mul_mat_id(ctx, lw.ffn_gate_up_exps, cur3, ids);
            const int64_t n_ff = gu->ne[0] / 2;
            gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
            up   = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
        } else {
            gate = ggml_mul_mat_id(ctx, lw.ffn_gate_exps, cur3, ids);
            up   = ggml_mul_mat_id(ctx, lw.ffn_up_exps,   cur3, ids);
        }
        ggml_tensor * act = ops::build_gated_activation(ctx, gate, up, arch.ffn_act);
        ggml_tensor * down = lw.ffn_down_exps_s
            ? ggml_mul_mat_id_ext(ctx, lw.ffn_down_exps, act, ids, lw.ffn_down_exps_s, nullptr)
            : ggml_mul_mat_id(ctx, lw.ffn_down_exps, act, ids);
        down = ggml_mul(ctx, down, ggml_reshape_3d(ctx, io_weights_, 1, n_used, 1));
        ggml_tensor * out = ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], 0);
        for (int32_t j = 1; j < n_used; ++j) {
            out = ggml_add(ctx, out, ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], static_cast<size_t>(j) * down->nb[1]));
        }
        emit_io_copy(ctx, gf, out, io_hit_sum_);
    };

    for (int attempt = 0; attempt < 2; ++attempt) {
        free_static_subgraphs();
        std::vector<ggml_cgraph *> static_gpu_gfs;
        std::vector<ggml_cgraph *> cpu_gfs;

        layer_has_shared_ffn_.assign(static_cast<size_t>(n_layers), 0u);
        layer_is_dense_.assign(static_cast<size_t>(n_layers), 0u);
        layer_mode_.assign(static_cast<size_t>(n_layers), 1u);
        layer_group_id_.assign(static_cast<size_t>(n_layers), -1);
        branch_.assign(static_cast<size_t>(n_layers), std::vector<Subgraph>(static_cast<size_t>(n_used) + 1));
        std::vector<uint8_t> need_grp_hit_only(ng, 0u);

        for (int32_t il = 0; il < n_layers; ++il) {
            const size_t li = static_cast<size_t>(il);
            const auto & lw = model_->layers()[li];
            const bool is_dense = (!lw.ffn_gate_inp && lw.ffn_gate && lw.ffn_up && lw.ffn_down);
            if (is_dense) {
                layer_is_dense_[li] = 1u;
                layer_mode_[li] = 0u;
                layer_has_shared_ffn_[li] = 1u;
                const size_t cap = 64u;
                ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                ggml_tensor * mlp = ops::build_dense_ffn(
                    ctx, io_moe_in_, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b,
                    lw.ffn_down, lw.ffn_down_b, arch.ffn_act, il);
                emit_io_copy(ctx, gf, mlp, io_mlp_out_);
                branch_[li][0] = {ctx, gf};
                static_gpu_gfs.push_back(gf);
                continue;
            }
            const ExpertLayerDisposition disp = cache_->layer_disposition(il);
            const int32_t gid = cache_->group_for_layer(il);
            const ExpertArenaTensors ar = (gid >= 0) ? cache_->arena_for_group(gid) : ExpertArenaTensors{};
            const bool cached_ok = (disp == ExpertLayerDisposition::Cached && gid >= 0 && ar.down &&
                                    (ar.fused ? ar.gate_up != nullptr : (ar.gate != nullptr && ar.up != nullptr)));
            if (disp == ExpertLayerDisposition::AlreadyOnGpu) {
                layer_mode_[li] = 2u;
            } else if (cached_ok) {
                layer_mode_[li] = 1u;
                layer_group_id_[li] = gid;
            } else {
                layer_mode_[li] = 3u;
            }

            const bool has_sh = lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp;
            auto emit_shared = [&](ggml_context * ctx, ggml_cgraph * gf) {
                ggml_tensor * mlp = ops::build_dense_ffn(
                    ctx, io_moe_in_, lw.ffn_gate_shexp, nullptr, lw.ffn_up_shexp, nullptr,
                    lw.ffn_down_shexp, nullptr, arch.ffn_act, il);
                if (lw.ffn_gate_inp_shexp) {
                    mlp = ggml_mul(ctx, mlp, ggml_sigmoid(ctx, ggml_mul_mat(ctx, lw.ffn_gate_inp_shexp, io_moe_in_)));
                }
                emit_io_copy(ctx, gf, mlp, io_mlp_out_);
            };

            if (layer_mode_[li] == 2u) {
                if (has_sh) { layer_has_shared_ffn_[li] = 1u; }
                const size_t cap = static_cast<size_t>(96 + n_used * 4);
                ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                if (has_sh) { emit_shared(ctx, gf); }
                append_direct_gpu_moe(ctx, gf, lw);
                branch_[li][0] = {ctx, gf};
                static_gpu_gfs.push_back(gf);
                continue;
            }
            if (layer_mode_[li] == 3u) {
                if (has_sh) {
                    layer_has_shared_ffn_[li] = 1u;
                    const size_t cap = 96u;
                    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
                    if (!ctx) { free_static_subgraphs(); return false; }
                    ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                    emit_shared(ctx, gf);
                    branch_[li][0] = {ctx, gf};
                    static_gpu_gfs.push_back(gf);
                }
                continue;
            }
            if (!has_sh) { need_grp_hit_only[static_cast<size_t>(gid)] = 1u; continue; }
            layer_has_shared_ffn_[li] = 1u;
            for (int32_t h = 0; h <= n_used; ++h) {
                const size_t cap = static_cast<size_t>(96 + h * 4);
                ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                emit_shared(ctx, gf);
                if (h > 0) { append_arena_experts(ctx, gf, ar, h); }
                branch_[li][static_cast<size_t>(h)] = {ctx, gf};
                static_gpu_gfs.push_back(gf);
            }
        }
        hit_experts_g_.assign(ng, std::vector<Subgraph>(static_cast<size_t>(n_used) + 1));
        for (uint32_t g = 0; g < ng; ++g) {
            if (!need_grp_hit_only[g]) { continue; }
            const ExpertArenaTensors ar = cache_->arena_for_group(static_cast<int32_t>(g));
            if (!ar.down || (ar.fused ? !ar.gate_up : (!ar.gate || !ar.up))) { continue; }
            for (int32_t h = 1; h <= n_used; ++h) {
                const size_t cap = static_cast<size_t>(48 + h * 4);
                ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                append_arena_experts(ctx, gf, ar, h);
                hit_experts_g_[g][static_cast<size_t>(h)] = {ctx, gf};
                static_gpu_gfs.push_back(gf);
            }
        }

        cpu_miss_.assign(static_cast<size_t>(n_layers), std::vector<Subgraph>(static_cast<size_t>(n_used) + 1));
        for (int32_t il = 0; il < n_layers; ++il) {
            const size_t li = static_cast<size_t>(il);
            if (layer_mode_[li] == 0u || layer_mode_[li] == 2u) { continue; }
            const auto & lw = model_->layers()[li];
            for (int32_t m = 1; m <= n_used; ++m) {
                const size_t cap = static_cast<size_t>(48 + m * 4);
                ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                ggml_tensor * cur3 = ggml_reshape_3d(ctx, c_moe_in_, n_embd_, 1, 1);
                ggml_tensor * ids  = c_miss_ids_[static_cast<size_t>(m)];
                ggml_tensor * gate = nullptr, * up = nullptr;
                if (lw.ffn_gate_up_exps) {
                    ggml_tensor * gu = ops::build_moe_proj_id(ctx, lw.ffn_gate_up_exps, lw.ffn_gate_up_exps_z40, cur3, ids, nullptr, lw.ffn_gate_up_exps_z4k);
                    const int64_t n_ff = gu->ne[0] / 2;
                    gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                    up   = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
                } else {
                    gate = ops::build_moe_proj_id(ctx, lw.ffn_gate_exps, lw.ffn_gate_exps_z40, cur3, ids, nullptr, lw.ffn_gate_exps_z4k);
                    up   = ops::build_moe_proj_id(ctx, lw.ffn_up_exps,   lw.ffn_up_exps_z40,   cur3, ids, nullptr, lw.ffn_up_exps_z4k);
                }
                ggml_tensor * act = ops::build_gated_activation(ctx, gate, up, arch.ffn_act);
                ggml_tensor * down = ops::build_moe_proj_id(ctx, lw.ffn_down_exps, lw.ffn_down_exps_z40, act, ids, lw.ffn_down_exps_s, lw.ffn_down_exps_z4k);
                down = ggml_mul(ctx, down, c_miss_weights_[static_cast<size_t>(m)]);
                ggml_tensor * out = ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], 0);
                for (int32_t j = 1; j < m; ++j) {
                    out = ggml_add(ctx, out, ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], static_cast<size_t>(j) * down->nb[1]));
                }
                emit_io_copy(ctx, gf, out, c_miss_sum_);
                cpu_miss_[li][static_cast<size_t>(m)] = {ctx, gf};
                cpu_gfs.push_back(gf);
            }
        }

        const int32_t last_il = n_layers - 1;
        const bool last_mlp = (layer_has_shared_ffn_[static_cast<size_t>(last_il)] != 0);
        for (int mode = 0; mode < 3; ++mode) {
            const size_t cap = 128;
            ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
            if (!ctx) { free_static_subgraphs(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            ggml_tensor * h_next = build_layer_post_moe(ctx, last_il, mode, last_mlp);
            if (io_layer_out_) {
                emit_io_copy(ctx, gf, arch.hc.enabled ? h_next : ggml_reshape_3d(ctx, h_next, n_embd_, 1, 1), io_layer_out_);
            }
            ggml_tensor * am = nullptr, * sm = nullptr, * normed = nullptr;
            ggml_tensor * lg = build_head_stage(ctx, gf, h_next, true, am, sm, io_normed_out_ ? &normed : nullptr);
            if (!lg) { free_static_subgraphs(); return false; }
            if (io_normed_out_ && normed) { emit_io_copy(ctx, gf, normed, io_normed_out_); }
            emit_io_copy(ctx, gf, lg, io_logits_);
            emit_io_copy(ctx, gf, am, io_argmax_);
            emit_io_copy(ctx, gf, sm, io_logits_sum_);
            post_lm_[mode] = {ctx, gf};
            static_gpu_gfs.push_back(gf);
        }

        size_t cpu_buf_sz = 0;
        bool static_pb = false, cpu_pb = false;
        const bool gpu_ok = reserve_and_bind_group(static_gpu_galloc_, gpu_buft, static_gpu_gfs, static_gpu_buf_size_, &static_pb);
        const bool cpu_ok = gpu_ok && (cpu_gfs.empty() || reserve_and_bind_group(cpu_galloc_, cpu_buft, cpu_gfs, cpu_buf_sz, &cpu_pb));
        if (gpu_ok && cpu_ok) {
            static_graphs_prebound_ = static_pb;
            cpu_graphs_prebound_ = !cpu_gfs.empty() && cpu_pb;
            built_arena_gen_ = cache_->arena_generation();
            built_glm_epoch_ = cache_->glm_coordinator() ? cache_->glm_coordinator()->graph_bucket_epoch() : 0u;
            timers_.static_rebuilds++; split_timers_.static_rebuilds++;
            return true;
        }
    }
    free_static_subgraphs();
    return false;
}

bool MoESplitHybridExecutor::rebuild_nkv_graphs(
        int32_t                   n_kv,
        const qsa::QsaKpoolPlan * qsa_plan,
        const NativeKvCache *     kv_contig,
        const PagedKvCache *      kv_paged,
        RecurrentStateStore *     recr_store) {
    if (n_kv <= 0 || n_kv > max_mask_nkv_ || !gpu_dev_) { return false; }
    if (qsa_active_ && qsa_plan) {
        if (static_cast<int32_t>(qsa_plan->n_pool) > qsa_max_n_pool_ ||
            static_cast<int32_t>(qsa_plan->n_new) > qsa_max_n_new_) {
            return false;
        }
    }
    if (gpu_backend_) { ggml_backend_synchronize(gpu_backend_); }
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    const int32_t n_layers = plan_.n_layers;
    const int32_t q_np = (qsa_active_ && qsa_plan) ? static_cast<int32_t>(qsa_plan->n_pool) : 0;
    const int32_t q_nn = (qsa_active_ && qsa_plan) ? static_cast<int32_t>(qsa_plan->n_new) : 0;

    for (int attempt = 0; attempt < 2; ++attempt) {
        free_nkv_graphs();
        std::vector<ggml_cgraph *> pre_gfs;
        pre_gfs.reserve(static_cast<size_t>(n_layers) * 3u);

        {
            const size_t cap = 320;
            ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 12288, nullptr, true});
            if (!ctx) { free_nkv_graphs(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            if (!build_layer_pre_moe(ctx, gf, 0, io_hc_state_, n_kv, qsa_plan, kv_contig, kv_paged, recr_store)) {
                free_sg_h(ctx, gf);
                free_nkv_graphs();
                return false;
            }
            pre_0_ = {ctx, gf};
            pre_gfs.push_back(gf);
        }

        if (n_layers > 1) {
            post_pre_.assign(static_cast<size_t>(n_layers - 1), std::vector<Subgraph>(3));
            for (int32_t il = 0; il + 1 < n_layers; ++il) {
                const bool has_mlp = (static_cast<size_t>(il) < layer_has_shared_ffn_.size() &&
                                      layer_has_shared_ffn_[static_cast<size_t>(il)] != 0);
                for (int mode = 0; mode < 3; ++mode) {
                    const size_t cap = 384;
                    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 16384, nullptr, true});
                    if (!ctx) { free_nkv_graphs(); return false; }
                    ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                    ggml_tensor * h_next = build_layer_post_moe(ctx, il, mode, has_mlp);
                    if (io_layer_out_) {
                        emit_io_copy(ctx, gf, model_->arch().hc.enabled ? h_next : ggml_reshape_3d(ctx, h_next, n_embd_, 1, 1), io_layer_out_);
                    }
                    if (!build_layer_pre_moe(ctx, gf, il + 1, h_next, n_kv, qsa_plan, kv_contig, kv_paged, recr_store)) {
                        free_sg_h(ctx, gf);
                        free_nkv_graphs();
                        return false;
                    }
                    post_pre_[static_cast<size_t>(il)][static_cast<size_t>(mode)] = {ctx, gf};
                    pre_gfs.push_back(gf);
                }
            }
        }

        bool pre_pb = false;
        if (reserve_and_bind_group(pre_moe_galloc_, gpu_buft, pre_gfs, pre_moe_buf_size_, &pre_pb)) {
            pre_moe_graphs_prebound_ = pre_pb;
            built_n_kv_       = n_kv;
            built_qsa_n_pool_ = q_np;
            built_qsa_n_new_  = q_nn;
            built_kv_tag_     = kv_paged ? static_cast<const void *>(kv_paged) : static_cast<const void *>(kv_contig);
            built_recr_tag_   = static_cast<const void *>(recr_store);
            timers_.nkv_rebuilds++; split_timers_.nkv_rebuilds++;
            return true;
        }
    }
    free_nkv_graphs();
    return false;
}

bool MoESplitHybridExecutor::parity_trace_enabled() const {
    return policy_snap_.get().parity_trace_layers != 0u;
}

bool MoESplitHybridExecutor::ensure_capture_io() {
    if (io_layer_out_ && io_normed_out_ && cap_io_buf_) { return true; }
    free_capture_io();
    if (!gpu_dev_) { return false; }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(gpu_dev_);
    if (!buft) { return false; }
    cap_io_ctx_ = ggml_init({ggml_tensor_overhead() * 8u + 1024u, nullptr, true});
    if (!cap_io_ctx_) { return false; }
    io_layer_out_ = ggml_new_tensor_3d(cap_io_ctx_, GGML_TYPE_F32, n_embd_, hc_, 1);
    io_normed_out_ = ggml_new_tensor_2d(cap_io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 256u);
    auto aup = [&](size_t v) { return (v % align == 0) ? v : (v + (align - (v % align))); };
    const size_t s1 = static_cast<size_t>(ggml_backend_buft_get_alloc_size(buft, io_layer_out_));
    const size_t s2 = static_cast<size_t>(ggml_backend_buft_get_alloc_size(buft, io_normed_out_));
    const size_t off2 = aup(s1);
    cap_io_buf_ = ggml_backend_buft_alloc_buffer(buft, aup(off2 + s2));
    if (!cap_io_buf_) { free_capture_io(); return false; }
    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(cap_io_buf_));
    if (ggml_backend_tensor_alloc(cap_io_buf_, io_layer_out_, base) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(cap_io_buf_, io_normed_out_, base + off2) != GGML_STATUS_SUCCESS) {
        free_capture_io();
        return false;
    }
    ggml_backend_buffer_clear(cap_io_buf_, 0);
    h_cap_lout_.assign(static_cast<size_t>(n_embd_) * static_cast<size_t>(hc_), 0.0f);
    h_cap_norm_.assign(static_cast<size_t>(n_embd_), 0.0f);
    return true;
}

void MoESplitHybridExecutor::free_capture_io() {
    if (cap_io_ctx_) { ggml_free(cap_io_ctx_); cap_io_ctx_ = nullptr; }
    if (cap_io_buf_) { ggml_backend_buffer_free(cap_io_buf_); cap_io_buf_ = nullptr; }
    io_layer_out_ = io_normed_out_ = nullptr;
    h_cap_lout_.clear();
    h_cap_norm_.clear();
}

int MoESplitHybridExecutor::prepare_tok_capture(
        const std::vector<HybridHiddenCaptureSpec> * caps,
        std::string * err_out) {
    const bool need = parity_trace_enabled() || (caps && !caps->empty());
    if (!need) { return 0; }
    if (!io_layer_out_ || !io_normed_out_) {
        if (!ensure_capture_io()) {
            if (err_out) { *err_out = "failed allocating hybrid split capture IO"; }
            return -1;
        }
        // Force one-time rebuild of static and n_kv subgraphs with capture copies attached.
        built_arena_gen_ = 0;
        built_n_kv_ = 0;
    }
    return 1;
}

void MoESplitHybridExecutor::snapshot_tok_trace(uint8_t lmode, int32_t n_used) {
    if (!parity_trace_enabled() || lmode == 0u || !h_topk_ || !h_weights_) { return; }
    const int32_t k = std::min<int32_t>(n_used, 32);
    for (int32_t j = 0; j < k; ++j) {
        cap_trace_topk_[j] = h_topk_[j];
        cap_trace_topw_[j] = h_weights_[j];
    }
}

void MoESplitHybridExecutor::emit_layer_trace_json(
        const char *    path,
        int32_t         nt,
        int32_t         il,
        const int32_t * topk,
        const float *   topw,
        int32_t         n_used,
        const float *   lout_f32,
        size_t          lout_elems) const {
    double sum_sq = 0.0, max_abs = 0.0;
    if (lout_f32) {
        for (size_t i = 0; i < lout_elems; ++i) {
            const double v = static_cast<double>(lout_f32[i]);
            sum_sq += v * v;
            const double av = std::fabs(v);
            if (av > max_abs) { max_abs = av; }
        }
    }
    std::fprintf(stderr, "{\"type\":\"layer_trace\",\"path\":\"%s\",\"nt\":%d,\"tok_idx\":0,\"il\":%d,\"topk\":[", path, nt, il);
    if (topk) {
        for (int32_t j = 0; j < n_used; ++j) { std::fprintf(stderr, "%s%d", j ? "," : "", topk[j]); }
    }
    std::fprintf(stderr, "],\"topw\":[");
    if (topw) {
        for (int32_t j = 0; j < n_used; ++j) { std::fprintf(stderr, "%s%.6g", j ? "," : "", static_cast<double>(topw[j])); }
    }
    std::fprintf(stderr, "],\"out_l2\":%.8g,\"out_max_abs\":%.8g}\n", std::sqrt(sum_sq), max_abs);
    std::fflush(stderr);
}

void MoESplitHybridExecutor::capture_tok_layer_out(
        int32_t                                il,
        std::vector<HybridHiddenCaptureSpec> * caps,
        uint8_t                                lmode,
        int32_t                                n_used) {
    if (!io_layer_out_ || !io_normed_out_ || !gpu_backend_) { return; }
    const bool is_last = (il + 1 == plan_.n_layers);
    const bool do_trace = parity_trace_enabled();
    const bool hc_en = model_->arch().hc.enabled;
    const size_t lout_elems = static_cast<size_t>(n_embd_) * static_cast<size_t>(hc_);
    bool need_lout = do_trace;
    bool need_norm = false;
    if (caps) {
        for (const auto & sp : *caps) {
            if (!sp.dst) { continue; }
            if (sp.layer == il || (is_last && ((sp.layer == -2 && hc_en) || sp.layer == -3))) {
                need_lout = true;
            }
            if (is_last && sp.layer == -1) { need_norm = true; }
        }
    }
    if (need_lout) {
        h_cap_lout_.resize(lout_elems);
        ggml_backend_tensor_get(io_layer_out_, h_cap_lout_.data(), 0, lout_elems * sizeof(float));
        if (caps) {
            for (auto & sp : *caps) {
                if (!sp.dst) { continue; }
                const bool match_hc = (is_last && sp.layer == -2 && hc_en);
                const bool match_pn = (is_last && sp.layer == -3);
                if (sp.layer == il || match_hc || match_pn) {
                    const bool collapse = ((sp.layer == il || match_pn) && hc_en && hc_ > 1);
                    sp.n_embd = (collapse || match_pn) ? n_embd_ : static_cast<int32_t>(lout_elems);
                    sp.n_tokens = 1;
                    if (collapse) {
                        sp.dst->assign(static_cast<size_t>(n_embd_), 0.0f);
                        const float inv = 1.0f / static_cast<float>(hc_);
                        for (int64_t c = 0; c < hc_; ++c) {
                            const float * s = h_cap_lout_.data() + static_cast<size_t>(c) * static_cast<size_t>(n_embd_);
                            for (int32_t d = 0; d < n_embd_; ++d) { (*sp.dst)[static_cast<size_t>(d)] += inv * s[d]; }
                        }
                    } else {
                        sp.dst->assign(h_cap_lout_.begin(), h_cap_lout_.begin() + static_cast<size_t>(sp.n_embd));
                    }
                }
            }
        }
        if (do_trace) {
            const bool is_dense = (lmode == 0u);
            emit_layer_trace_json("hybrid_split_tok", 1, il,
                                  is_dense ? nullptr : cap_trace_topk_,
                                  is_dense ? nullptr : cap_trace_topw_,
                                  is_dense ? 0 : std::min<int32_t>(n_used, 32),
                                  h_cap_lout_.data(), lout_elems);
        }
    }
    if (need_norm) {
        h_cap_norm_.resize(static_cast<size_t>(n_embd_));
        ggml_backend_tensor_get(io_normed_out_, h_cap_norm_.data(), 0, static_cast<size_t>(n_embd_) * sizeof(float));
        for (auto & sp : *caps) {
            if (sp.dst && sp.layer == -1) {
                sp.n_embd = n_embd_;
                sp.n_tokens = 1;
                *sp.dst = h_cap_norm_;
            }
        }
    }
}

void MoESplitHybridExecutor::dump_split_timers_if_env() const {
    if (policy_snap_.get().split_timers == 0u) { return; }
    std::fprintf(stderr,
        "{\"type\":\"hybrid_split_timers\",\"eval_tokens\":%llu,\"moe_hit_launches\":%llu,"
        "\"moe_miss_launches\":%llu,\"sync_calls\":%llu,\"batch_calls\":%llu,"
        "\"batch_tokens\":%llu,\"batch_hit_pairs\":%llu,\"batch_miss_pairs\":%llu,"
        "\"batch_unique_hits\":%llu,\"batch_unique_misses\":%llu}\n",
        static_cast<unsigned long long>(timers_.eval_tokens),
        static_cast<unsigned long long>(timers_.moe_hit_launches),
        static_cast<unsigned long long>(timers_.moe_miss_launches),
        static_cast<unsigned long long>(timers_.sync_calls),
        static_cast<unsigned long long>(timers_.batch_calls),
        static_cast<unsigned long long>(timers_.batch_tokens),
        static_cast<unsigned long long>(timers_.batch_hit_pairs),
        static_cast<unsigned long long>(timers_.batch_miss_pairs),
        static_cast<unsigned long long>(timers_.batch_unique_hits),
        static_cast<unsigned long long>(timers_.batch_unique_misses));
    std::fflush(stderr);
}

} // namespace zwaan::native
