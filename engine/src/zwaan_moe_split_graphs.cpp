// Zwaan Native Split-Tier MoE Decode Executor — Fused Subgraph Builders & Scratch Reservation.
// Split out of zwaan_moe_split_exec.cpp to keep translation units cohesive and <850 lines.

#include "zwaan_arch_ops.h"
#include "zwaan_moe_split_exec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace zwaan::native {

bool is_prebound_gallocr_buft_name(const char * bname) {
    if (!bname || !bname[0]) { return false; }
    static const char * const kReject[] = {"Host", "Split", "Meta_", "OpenCL", "SYCL", "ZDNN"};
    for (const char * bad : kReject) {
        if (std::strstr(bname, bad) != nullptr) { return false; }
    }
    return std::strcmp(bname, "CPU") == 0 ||
           std::strncmp(bname, "CUDA", 4) == 0 ||
           std::strncmp(bname, "ROCm", 4) == 0 ||
           std::strncmp(bname, "MTL", 3) == 0 ||
           std::strncmp(bname, "Metal", 5) == 0 ||
           std::strncmp(bname, "Vulkan", 6) == 0;
}

static bool tensor_chain_bound(const ggml_tensor * t) {
    if (!t || !t->data) { return false; }
    const ggml_tensor * cur = t;
    for (int hop = 0; hop < 8 && cur->view_src; ++hop) {
        if (!cur->data || (cur->view_src->buffer && !cur->buffer)) { return false; }
        cur = cur->view_src;
    }
    return cur->data != nullptr && !cur->view_src;
}

void MoESplitDecodeExecutor::emit_io_output(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  node,
        ggml_tensor *  io_dst) {
    // Direct-bind freshly computed contiguous op outputs into persistent io_buf_ slots to
    // eliminate D2D ggml_cpy kernels (falls back cleanly to ggml_cpy for views/non-contiguous).
    const bool can_bind = node && io_dst && io_buf_ && io_dst->data != nullptr &&
        !node->view_src && !node->data && !node->buffer &&
        node->op != GGML_OP_NONE && node->op != GGML_OP_VIEW &&
        node->op != GGML_OP_RESHAPE && node->op != GGML_OP_PERMUTE &&
        node->op != GGML_OP_TRANSPOSE && node->op != GGML_OP_CPY &&
        node->type == io_dst->type &&
        ggml_are_same_shape(node, io_dst) &&
        ggml_is_contiguous(node) &&
        ggml_nbytes(node) == ggml_nbytes(io_dst) &&
        (ggml_backend_tensor_alloc(io_buf_, node, io_dst->data) == GGML_STATUS_SUCCESS);
    if (can_bind) {
        ggml_set_output(node);
        ggml_build_forward_expand(gf, node);
    } else {
        ggml_build_forward_expand(gf, ggml_cpy(ctx, node, io_dst));
    }
}

bool MoESplitDecodeExecutor::reserve_and_bind_group(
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
    if (!max_gf) { return false; }
    if (!ggml_gallocr_reserve(galloc, max_gf)) { return false; }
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
                if (!tensor_chain_bound(node)) { all_prebound = false; break; }
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (node->src[j] && !tensor_chain_bound(node->src[j])) { all_prebound = false; break; }
                }
            }
        }
    }
    out_buf_size = reserved_sz;
    if (out_all_prebound) { *out_all_prebound = all_prebound; }
    return true;
}

ggml_tensor * MoESplitDecodeExecutor::build_layer_post_moe(
        ggml_context * ctx,
        int32_t        il,
        int            mode,
        bool           has_mlp) {
    const auto & arch = model_->arch();
    const auto & lw = model_->layers()[static_cast<size_t>(il)];
    const bool is_dense = (static_cast<size_t>(il) < layer_is_dense_.size() &&
                           layer_is_dense_[static_cast<size_t>(il)] != 0);
    ggml_tensor * cur = nullptr;
    if (is_dense) {
        cur = io_mlp_out_;
    } else {
        ggml_tensor * moe = (mode == 0) ? io_miss_sum_
                          : (mode == 1) ? io_hit_sum_
                                        : ggml_add(ctx, io_hit_sum_, io_miss_sum_);
        if (is_gemma4_moe_) {
            moe = ops::build_norm(ctx, moe, lw.ffn_post_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
            cur = ggml_add(ctx, io_mlp_out_, moe);
        } else {
            cur = has_mlp ? ggml_add(ctx, moe, io_mlp_out_) : moe;
        }
    }
    if (lw.ffn_post_norm) {
        cur = ops::build_norm(ctx, cur, lw.ffn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
    }
    ggml_tensor * h_next = ggml_add(ctx, cur, io_ffn_inp_);
    if (lw.layer_out_scale) {
        h_next = ggml_mul(ctx, h_next, lw.layer_out_scale);
    }
    return h_next;
}

ggml_tensor * MoESplitDecodeExecutor::build_layer_pre_moe(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        int32_t               il,
        ggml_tensor *         h_in,
        int32_t               n_kv,
        int32_t               n_kv_swa,
        bool                  swa_ring,
        const NativeKvCache * kv_contig,
        const PagedKvCache *  kv_paged) {
    const auto & arch = model_->arch();
    const auto & lw = model_->layers()[static_cast<size_t>(il)];
    ggml_tensor * k_rot = kv_paged ? kv_paged->k_rot_at(il) : kv_contig->k_rot_at(il);
    ggml_tensor * v_rot = kv_paged ? kv_paged->v_rot_at(il) : kv_contig->v_rot_at(il);
    const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                        arch.is_swa_layer[static_cast<size_t>(il)] != 0;
    const int64_t hd_k = arch.head_dim_k_at(il);
    const int64_t hd_v = arch.head_dim_v_at(il);
    const int64_t hkv_l = arch.head_kv_at(il);
    const int64_t rope_dim = (is_swa && arch.rope_dim_swa > 0) ? arch.rope_dim_swa : arch.rope_dim;
    const float rope_base = is_swa ? arch.rope_freq_base_swa : arch.rope_freq_base;
    const float attn_scale = (arch.attn_scale > 0.0f) ? arch.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd_k)));
    const float kq_scale = arch.prescale_q ? 1.0f : attn_scale;
    const bool has_kv_l = (lw.wk != nullptr);
    const bool layer_is_ring = is_swa && swa_ring && kv_contig->layer_is_swa_ring(il);
    const int32_t layer_n_kv = layer_is_ring ? n_kv_swa : n_kv;
    ggml_tensor * layer_kv_idx = (layer_is_ring && io_kv_idx_swa_) ? io_kv_idx_swa_ : io_kv_idx_;
    ggml_tensor * mask_src = is_swa ? io_mask_swa_ : io_mask_;
    ggml_tensor * mask_v = ggml_view_4d(ctx, mask_src, layer_n_kv, 1, 1, 1,
                                        mask_src->nb[1], mask_src->nb[2], mask_src->nb[3], 0);
    ggml_tensor * inpSA = h_in;
    ggml_tensor * cur = lw.attn_norm
        ? ops::build_norm(ctx, h_in, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps)
        : h_in;
    ggml_tensor * Qcur = ggml_mul_mat(ctx, lw.wq, cur);
    if (lw.bq) { Qcur = ggml_add(ctx, Qcur, lw.bq); }
    Qcur = ggml_reshape_3d(ctx, Qcur, hd_k, arch.n_head, 1);

    ggml_tensor * Kcur = nullptr, * Vcur = nullptr;
    if (has_kv_l) {
        Kcur = ggml_mul_mat(ctx, lw.wk, cur);
        if (lw.bk) { Kcur = ggml_add(ctx, Kcur, lw.bk); }
        Vcur = lw.wv ? ggml_mul_mat(ctx, lw.wv, cur) : Kcur;
        if (lw.bv) { Vcur = ggml_add(ctx, Vcur, lw.bv); }
        Kcur = ggml_reshape_3d(ctx, Kcur, hd_k, hkv_l, 1);
    }
    if (arch.use_qk_norm) {
        Qcur = ops::build_qk_norm(ctx, Qcur, lw.attn_q_norm, arch.norm_kind, arch.norm_eps, hd_k, arch.n_head, 1);
        if (has_kv_l) {
            Kcur = ops::build_qk_norm(ctx, Kcur, lw.attn_k_norm, arch.norm_kind, arch.norm_eps, hd_k, hkv_l, 1);
        }
    }
    if (has_kv_l && arch.v_unscaled_rms_norm) {
        Vcur = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, Vcur, hd_v, hkv_l, 1), arch.norm_eps);
    }
    Qcur = ops::build_rope(ctx, Qcur, io_pos_, lw.rope_freqs, arch.rope_mode, rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
    if (has_kv_l) {
        Kcur = ops::build_rope(ctx, Kcur, io_pos_, lw.rope_freqs, arch.rope_mode, rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
    }
    if (arch.prescale_q) { Qcur = ggml_scale(ctx, Qcur, attn_scale); }
    if (k_rot) {
        Qcur = ops::apply_hadamard_rot(ctx, Qcur, k_rot);
        if (has_kv_l) { Kcur = ops::apply_hadamard_rot(ctx, Kcur, k_rot); }
    }
    if (has_kv_l) {
        if (v_rot) { Vcur = ops::apply_hadamard_rot(ctx, Vcur, v_rot); }
        ggml_tensor * kv_k = kv_paged ? kv_paged->k_layer(il, kv_paged->default_exec_tier()) : kv_contig->k_layer(il);
        ggml_tensor * kv_v = kv_paged ? kv_paged->v_layer(il, kv_paged->default_exec_tier()) : kv_contig->v_layer(il);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_k, ggml_view_2d(ctx, Kcur, hd_k * hkv_l, 1, Kcur->nb[2], 0), layer_kv_idx));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_v, ggml_reshape_2d(ctx, Vcur, hd_v * hkv_l, 1), layer_kv_idx));
    }

    ggml_tensor * q4 = ggml_view_4d(ctx, Qcur, Qcur->ne[0], Qcur->ne[1], 1, 1, Qcur->nb[1], Qcur->nb[2], Qcur->nb[2], 0);
    ggml_tensor * qp = ggml_permute(ctx, q4, 0, 2, 1, 3);
    ggml_tensor * kr = kv_paged ? kv_paged->build_k_read_view(ctx, il, kv_paged->default_exec_tier(), layer_n_kv)
                                : kv_contig->build_k_read_view(ctx, il, layer_n_kv);
    ggml_tensor * vr = kv_paged ? kv_paged->build_v_read_view(ctx, il, kv_paged->default_exec_tier(), layer_n_kv)
                                : kv_contig->build_v_read_view(ctx, il, layer_n_kv);
    ggml_tensor * kp = ggml_permute(ctx, kr, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx, vr, 0, 2, 1, 3);
    if (use_flash_attn_) {
        cur = ggml_flash_attn_ext(ctx, qp, kp, vp, mask_v, kq_scale, 0.0f, arch.attn_logit_softcap);
        const int32_t fa_n_kv_max = (is_swa && arch.sliding_window > 0)
            ? static_cast<int32_t>(std::min<int64_t>(arch.sliding_window, layer_n_kv))
            : 0;
        ggml_flash_attn_ext_set_n_kv_max(cur, fa_n_kv_max);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        if (v_rot) { cur = ops::apply_hadamard_rot(ctx, cur, v_rot); }
        cur = ggml_reshape_2d(ctx, cur, hd_v * arch.n_head, 1);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        if (arch.attn_logit_softcap > 0.0f) {
            kq = ops::build_softcap(ctx, ggml_scale(ctx, kq, kq_scale), arch.attn_logit_softcap);
            kq = ggml_soft_max_ext(ctx, kq, mask_v, 1.0f, 0.0f);
        } else {
            kq = ggml_soft_max_ext(ctx, kq, mask_v, kq_scale, 0.0f);
        }
        cur = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vp)), kq), 0, 2, 1, 3),
                           hd_v * arch.n_head, 1);
    }
    cur = ggml_mul_mat(ctx, lw.wo, cur);
    if (lw.bo) { cur = ggml_add(ctx, cur, lw.bo); }
    if (lw.attn_post_norm) { cur = ops::build_norm(ctx, cur, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps); }
    ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
    emit_io_output(ctx, gf, ffn_inp, io_ffn_inp_);

    const bool is_dense = (static_cast<size_t>(il) < layer_is_dense_.size() &&
                           layer_is_dense_[static_cast<size_t>(il)] != 0);
    if (is_dense) {
        ggml_tensor * dense_in = lw.ffn_norm
            ? ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps)
            : ffn_inp;
        emit_io_output(ctx, gf, dense_in, io_moe_in_);
        return ffn_inp;
    }

    ggml_tensor * moe_in = nullptr;
    ggml_tensor * logits = nullptr;
    if (is_gemma4_moe_) {
        moe_in = ops::build_norm(ctx, ffn_inp, lw.ffn_pre_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
        ggml_tensor * r_in = ggml_rms_norm(ctx, ffn_inp, arch.norm_eps);
        r_in = ggml_scale(ctx, r_in, 1.0f / std::sqrt(static_cast<float>(arch.n_embd)));
        r_in = ggml_mul(ctx, r_in, lw.ffn_gate_inp_s);
        logits = ggml_mul_mat(ctx, lw.ffn_gate_inp, r_in);
    } else {
        moe_in = lw.ffn_norm ? ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps) : ffn_inp;
        logits = ggml_mul_mat(ctx, lw.ffn_gate_inp, moe_in);
    }
    emit_io_output(ctx, gf, moe_in, io_moe_in_);

    if (lw.ffn_gate_inp_b) { logits = ggml_add(ctx, logits, lw.ffn_gate_inp_b); }
    ggml_tensor * probs = nullptr;
    switch (arch.moe.gating) {
        case MoeGatingFunc::Softmax:       probs = ggml_soft_max(ctx, logits); break;
        case MoeGatingFunc::Sigmoid:       probs = ggml_sigmoid(ctx, logits); break;
        case MoeGatingFunc::SoftmaxWeight: probs = logits; break;
        case MoeGatingFunc::SqrtSoftplus:  probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits)); break;
    }
    const int64_t layer_n_exp = lw.ffn_gate_inp->ne[1];
    ggml_tensor * sel = ggml_argsort_top_k(ctx, probs, n_used_);
    ggml_tensor * p3 = ggml_reshape_3d(ctx, probs, 1, layer_n_exp, 1);
    ggml_tensor * w  = ggml_get_rows(ctx, p3, sel); // [1, n_used, 1]
    ggml_tensor * w2 = ggml_reshape_2d(ctx, w, n_used_, 1);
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
    emit_io_output(ctx, gf, sel, io_topk_);
    emit_io_output(ctx, gf, w2,  io_weights_);
    return ffn_inp;
}

bool MoESplitDecodeExecutor::build_static_subgraphs() {
    if (fail_next_static_rebuild_.exchange(false, std::memory_order_acq_rel)) {
        free_static_subgraphs();
        return false;
    }
    if (!cache_ || !cache_->active() || !gpu_dev_) { return false; }
    const uint32_t ng = cache_->num_groups();
    if (ng == 0) { return false; }
    const auto & arch = model_->arch();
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
        emit_io_output(ctx, gf, out, io_hit_sum_);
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
        down = ggml_mul(ctx, down, ggml_reshape_3d(ctx, io_weights_, 1, n_used_, 1));
        ggml_tensor * out = ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], 0);
        for (int32_t j = 1; j < n_used_; ++j) {
            out = ggml_add(ctx, out, ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], static_cast<size_t>(j) * down->nb[1]));
        }
        emit_io_output(ctx, gf, out, io_hit_sum_);
    };

    for (int attempt = 0; attempt < 2; ++attempt) {
        free_static_subgraphs();
        std::vector<ggml_cgraph *> static_gpu_gfs;
        std::vector<ggml_cgraph *> cpu_gfs;

        layer_has_shared_ffn_.assign(static_cast<size_t>(n_layers_), 0u);
        layer_mode_.assign(static_cast<size_t>(n_layers_), 1u);
        layer_group_id_.assign(static_cast<size_t>(n_layers_), -1);
        branch_.assign(static_cast<size_t>(n_layers_), std::vector<Subgraph>(static_cast<size_t>(n_used_) + 1));
        std::vector<uint8_t> need_grp_hit_only(ng, 0u);

        for (int32_t il = 0; il < n_layers_; ++il) {
            const auto & lw = model_->layers()[static_cast<size_t>(il)];
            const size_t li = static_cast<size_t>(il);
            const bool is_dense = (li < layer_is_dense_.size() && layer_is_dense_[li] != 0);
            if (is_dense) {
                layer_mode_[li] = 0u;
                layer_has_shared_ffn_[li] = 1u;
                const size_t cap = 64u;
                ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                ggml_tensor * mlp = ops::build_dense_ffn(
                    ctx, io_moe_in_, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b,
                    lw.ffn_down, lw.ffn_down_b, arch.ffn_act, il);
                emit_io_output(ctx, gf, mlp, io_mlp_out_);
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

            const bool has_g4 = is_gemma4_moe_ && lw.ffn_gate && lw.ffn_up && lw.ffn_down;
            const bool has_sh = !is_gemma4_moe_ && lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp;
            auto emit_shared = [&](ggml_context * ctx, ggml_cgraph * gf) {
                ggml_tensor * mlp = nullptr;
                if (has_g4) {
                    mlp = ops::build_norm(ctx, io_ffn_inp_, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps);
                    mlp = ops::build_dense_ffn(ctx, mlp, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, arch.ffn_act, il);
                    mlp = ops::build_norm(ctx, mlp, lw.ffn_post_norm_1, nullptr, arch.norm_kind, arch.norm_eps);
                } else {
                    mlp = ops::build_dense_ffn(ctx, io_moe_in_, lw.ffn_gate_shexp, nullptr, lw.ffn_up_shexp, nullptr, lw.ffn_down_shexp, nullptr, arch.ffn_act, il);
                    if (lw.ffn_gate_inp_shexp) {
                        ggml_tensor * sg = ggml_sigmoid(ctx, ggml_mul_mat(ctx, lw.ffn_gate_inp_shexp, io_moe_in_));
                        mlp = ggml_mul(ctx, mlp, sg);
                    }
                }
                emit_io_output(ctx, gf, mlp, io_mlp_out_);
            };

            if (layer_mode_[li] == 2u) {
                if (has_g4 || has_sh) { layer_has_shared_ffn_[li] = 1u; }
                const size_t cap = static_cast<size_t>(96 + n_used_ * 4);
                ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                if (has_g4 || has_sh) { emit_shared(ctx, gf); }
                append_direct_gpu_moe(ctx, gf, lw);
                branch_[li][0] = {ctx, gf};
                static_gpu_gfs.push_back(gf);
                continue;
            }
            if (layer_mode_[li] == 3u) {
                if (has_g4 || has_sh) {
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
            if (!has_g4 && !has_sh) {
                need_grp_hit_only[static_cast<size_t>(gid)] = 1u;
                continue;
            }
            layer_has_shared_ffn_[li] = 1u;
            for (int32_t h = 0; h <= n_used_; ++h) {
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

        hit_experts_g_.assign(ng, std::vector<Subgraph>(static_cast<size_t>(n_used_) + 1));
        for (uint32_t g = 0; g < ng; ++g) {
            if (!need_grp_hit_only[g]) { continue; }
            const ExpertArenaTensors ar = cache_->arena_for_group(static_cast<int32_t>(g));
            if (!ar.down || (ar.fused ? !ar.gate_up : (!ar.gate || !ar.up))) { continue; }
            for (int32_t h = 1; h <= n_used_; ++h) {
                const size_t cap = static_cast<size_t>(48 + h * 4);
                ggml_context * ctx = ggml_init({ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                append_arena_experts(ctx, gf, ar, h);
                hit_experts_g_[g][static_cast<size_t>(h)] = {ctx, gf};
                static_gpu_gfs.push_back(gf);
            }
        }

        // B. cpu_miss_[il][m] (m = 1..n_used) for CachedMoe and CpuFallbackMoe layers.
        cpu_miss_.assign(static_cast<size_t>(n_layers_), std::vector<Subgraph>(static_cast<size_t>(n_used_) + 1));
        for (int32_t il = 0; il < n_layers_; ++il) {
            const size_t li = static_cast<size_t>(il);
            if (layer_mode_[li] == 0u || layer_mode_[li] == 2u) { continue; }
            const auto & lw = model_->layers()[li];
            for (int32_t m = 1; m <= n_used_; ++m) {
                const size_t cap = static_cast<size_t>(48 + m * 4);
                const size_t meta = ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096;
                ggml_context * ctx = ggml_init({meta, nullptr, true});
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
                ggml_build_forward_expand(gf, ggml_cpy(ctx, out, c_miss_sum_));
                cpu_miss_[li][static_cast<size_t>(m)] = {ctx, gf};
                cpu_gfs.push_back(gf);
            }
        }

        // C. Fused post_lm_[pmode] (post_moe[n_layers - 1] + final norm + lm_head + argmax + finite guard).
        const int32_t last_il = n_layers_ - 1;
        const bool last_mlp = (layer_has_shared_ffn_[static_cast<size_t>(last_il)] != 0);
        for (int mode = 0; mode < 3; ++mode) {
            const size_t meta = ggml_tensor_overhead() * 96 + ggml_graph_overhead_custom(96, false) + 4096;
            ggml_context * ctx = ggml_init({meta, nullptr, true});
            if (!ctx) { free_static_subgraphs(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 96, false);
            ggml_tensor * h_next = build_layer_post_moe(ctx, last_il, mode, last_mlp);
            ggml_tensor * hn = ops::build_norm(ctx, h_next, model_->output_norm(), nullptr, arch.norm_kind, arch.norm_eps);
            ggml_tensor * lg = ggml_mul_mat(ctx, model_->output(), hn);
            if (model_->output_b()) { lg = ggml_add(ctx, lg, model_->output_b()); }
            if (arch.final_logit_softcap > 0.0f) { lg = ops::build_softcap(ctx, lg, arch.final_logit_softcap); }
            emit_io_output(ctx, gf, lg, io_logits_);
            ggml_tensor * am = ggml_argmax(ctx, lg);
            ggml_tensor * sm = ggml_sum_rows(ctx, lg);
            emit_io_output(ctx, gf, am, io_argmax_);
            emit_io_output(ctx, gf, sm, io_logits_sum_);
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
            timers_.static_rebuilds++;
            return true;
        }
    }
    free_static_subgraphs();
    return false;
}

bool MoESplitDecodeExecutor::rebuild_nkv_graphs(
        int32_t               n_kv,
        const NativeKvCache * kv_contig,
        const PagedKvCache *  kv_paged) {
    const bool swa_ring = !kv_paged && kv_contig && kv_contig->is_swa_ring_active();
    const int32_t n_kv_swa = swa_ring ? std::min<int32_t>(n_kv, kv_contig->swa_kv_capacity()) : n_kv;
    if (n_kv > max_mask_nkv_ || n_kv_swa > max_mask_swa_nkv_ || !gpu_dev_) {
        return false;
    }
    if (gpu_backend_) {
        ggml_backend_synchronize(gpu_backend_);
    }
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);

    for (int attempt = 0; attempt < 2; ++attempt) {
        free_nkv_graphs();
        std::vector<ggml_cgraph *> pre_gfs;
        pre_gfs.reserve(static_cast<size_t>(n_layers_) * 3u);

        // Layer 0 standalone pre_moe.
        {
            const size_t cap = 192;
            const size_t meta = ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 8192;
            ggml_context * ctx = ggml_init({meta, nullptr, true});
            if (!ctx) { free_nkv_graphs(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            (void)build_layer_pre_moe(ctx, gf, 0, io_h_state_, n_kv, n_kv_swa, swa_ring, kv_contig, kv_paged);
            pre_0_ = {ctx, gf};
            pre_gfs.push_back(gf);
        }

        // Fused post_moe[il][pmode] + pre_moe[il+1] for il in [0..n_layers-2].
        if (n_layers_ > 1) {
            post_pre_.assign(static_cast<size_t>(n_layers_ - 1), std::vector<Subgraph>(3));
            for (int32_t il = 0; il + 1 < n_layers_; ++il) {
                const bool has_mlp = (static_cast<size_t>(il) < layer_has_shared_ffn_.size() &&
                                      layer_has_shared_ffn_[static_cast<size_t>(il)] != 0);
                for (int mode = 0; mode < 3; ++mode) {
                    const size_t cap = 240;
                    const size_t meta = ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 12288;
                    ggml_context * ctx = ggml_init({meta, nullptr, true});
                    if (!ctx) { free_nkv_graphs(); return false; }
                    ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                    ggml_tensor * h_next = build_layer_post_moe(ctx, il, mode, has_mlp);
                    (void)build_layer_pre_moe(ctx, gf, il + 1, h_next, n_kv, n_kv_swa, swa_ring, kv_contig, kv_paged);
                    post_pre_[static_cast<size_t>(il)][static_cast<size_t>(mode)] = {ctx, gf};
                    pre_gfs.push_back(gf);
                }
            }
        }

        bool pre_pb = false;
        if (reserve_and_bind_group(pre_moe_galloc_, gpu_buft, pre_gfs, pre_moe_buf_size_, &pre_pb)) {
            pre_moe_graphs_prebound_ = pre_pb;
            built_n_kv_ = n_kv;
            built_n_kv_swa_ = n_kv_swa;
            built_kv_tag_ = kv_paged ? static_cast<const void *>(kv_paged) : static_cast<const void *>(kv_contig);
            timers_.nkv_rebuilds++;
            return true;
        }
    }
    free_nkv_graphs();
    return false;
}

} // namespace zwaan::native
