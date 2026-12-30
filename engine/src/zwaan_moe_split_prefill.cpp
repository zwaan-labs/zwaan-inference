// Zwaan Native Split-Tier MoE Prefill Executor (Z6.3).
// Reuses GPU-resident ExpertCache slots during prefill:
//   - All-hit fast path: zero moe_in D2H, zero compaction, batched GPU mul_mat_id on cache arena.
//   - Partial-hit path (n_tokens <= 256): compacts valid hit/miss (t, j) pairs with ZERO -1 IDs
//     (CUDA mmvq.cu casts negative IDs to uint32_t), overlapping GPU hits with CPU misses.

#include "zwaan_arch_ops.h"
#include "zwaan_moe_split_exec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace zwaan::native {

namespace {

inline size_t align_up_pp(size_t v, size_t a) {
    if (a <= 1) { return v; }
    const size_t r = v % a;
    return r == 0 ? v : (v + (a - r));
}

inline void emit_pp_io(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        ggml_backend_buffer_t buf,
        ggml_tensor *         node,
        ggml_tensor *         io_dst) {
    const bool can_bind = node && io_dst && buf && io_dst->data != nullptr &&
        !node->view_src && !node->data && !node->buffer &&
        node->op != GGML_OP_NONE && node->op != GGML_OP_VIEW &&
        node->op != GGML_OP_RESHAPE && node->op != GGML_OP_PERMUTE &&
        node->op != GGML_OP_TRANSPOSE && node->op != GGML_OP_CPY &&
        node->type == io_dst->type &&
        ggml_are_same_shape(node, io_dst) &&
        ggml_is_contiguous(node) &&
        ggml_nbytes(node) == ggml_nbytes(io_dst) &&
        (ggml_backend_tensor_alloc(buf, node, io_dst->data) == GGML_STATUS_SUCCESS);
    if (can_bind) {
        ggml_set_output(node);
        ggml_build_forward_expand(gf, node);
    } else {
        ggml_build_forward_expand(gf, ggml_cpy(ctx, node, io_dst));
    }
}

using PpBuffers = MoESplitPrefillScratch;

inline bool ensure_reusable_buft_buf(
        ggml_backend_buffer_type_t buft,
        ggml_backend_buffer_t &    buf,
        size_t &                   cap,
        size_t                     need,
        size_t                     align) {
    if (need == 0) { return true; }
    if (buf && cap >= need) { return true; }
    const size_t old_cap = cap;
    if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; cap = 0; }
    const size_t alloc_sz = align_up_pp(std::max(need, old_cap + old_cap / 2u), align);
    buf = ggml_backend_buft_alloc_buffer(buft, alloc_sz);
    if (!buf) { return false; }
    cap = alloc_sz;
    return true;
}

inline ggml_context * init_ctx_from_scratch(std::vector<uint8_t> & scratch, size_t meta_bytes) {
    if (scratch.size() < meta_bytes) { scratch.resize(meta_bytes); }
    return ggml_init({meta_bytes, scratch.data(), true});
}

struct PpPreInputs {
    int32_t               n_tokens = 0;
    int32_t               n_kv     = 0;
    int32_t               n_kv_swa = 0;
    bool                  swa_ring = false;
    bool                  use_fa   = true;
    bool                  is_g4    = false;
    int32_t               n_used   = 0;
    const NativeKvCache * kv_c     = nullptr;
    const PagedKvCache *  kv_p     = nullptr;
    const PpBuffers *     pp       = nullptr;
};

void build_pp_pre_moe(
        ggml_context *            ctx,
        ggml_cgraph *             gf,
        const NativeWeightModel & model,
        int32_t                   il,
        const PpPreInputs &       in) {
    const auto & arch = model.arch();
    const auto & lw = model.layers()[static_cast<size_t>(il)];
    const PpBuffers & pp = *in.pp;
    ggml_tensor * k_rot = in.kv_p ? in.kv_p->k_rot_at(il) : in.kv_c->k_rot_at(il);
    ggml_tensor * v_rot = in.kv_p ? in.kv_p->v_rot_at(il) : in.kv_c->v_rot_at(il);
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
    const bool layer_is_ring = is_swa && in.swa_ring && in.kv_c && in.kv_c->layer_is_swa_ring(il);
    const int32_t layer_n_kv = layer_is_ring ? in.n_kv_swa : in.n_kv;
    ggml_tensor * layer_kv_idx = (layer_is_ring && pp.kv_idx_swa) ? pp.kv_idx_swa : pp.kv_idx;
    ggml_tensor * layer_mask = is_swa ? pp.mask_swa : pp.mask;

    ggml_tensor * inpSA = pp.h_state;
    ggml_tensor * cur = lw.attn_norm
        ? ops::build_norm(ctx, pp.h_state, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps)
        : pp.h_state;
    ggml_tensor * Qcur = ggml_mul_mat(ctx, lw.wq, cur);
    if (lw.bq) { Qcur = ggml_add(ctx, Qcur, lw.bq); }
    Qcur = ggml_reshape_3d(ctx, Qcur, hd_k, arch.n_head, in.n_tokens);

    ggml_tensor * Kcur = nullptr, * Vcur = nullptr;
    if (has_kv_l) {
        Kcur = ggml_mul_mat(ctx, lw.wk, cur);
        if (lw.bk) { Kcur = ggml_add(ctx, Kcur, lw.bk); }
        Vcur = lw.wv ? ggml_mul_mat(ctx, lw.wv, cur) : Kcur;
        if (lw.bv) { Vcur = ggml_add(ctx, Vcur, lw.bv); }
        Kcur = ggml_reshape_3d(ctx, Kcur, hd_k, hkv_l, in.n_tokens);
    }
    if (arch.use_qk_norm) {
        Qcur = ops::build_qk_norm(ctx, Qcur, lw.attn_q_norm, arch.norm_kind, arch.norm_eps, hd_k, arch.n_head, in.n_tokens);
        if (has_kv_l) {
            Kcur = ops::build_qk_norm(ctx, Kcur, lw.attn_k_norm, arch.norm_kind, arch.norm_eps, hd_k, hkv_l, in.n_tokens);
        }
    }
    if (has_kv_l && arch.v_unscaled_rms_norm) {
        Vcur = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, Vcur, hd_v, hkv_l, in.n_tokens), arch.norm_eps);
    }
    Qcur = ops::build_rope(ctx, Qcur, pp.pos, lw.rope_freqs, arch.rope_mode, rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
    if (has_kv_l) {
        Kcur = ops::build_rope(ctx, Kcur, pp.pos, lw.rope_freqs, arch.rope_mode, rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
    }
    if (arch.prescale_q) { Qcur = ggml_scale(ctx, Qcur, attn_scale); }
    if (k_rot) {
        Qcur = ops::apply_hadamard_rot(ctx, Qcur, k_rot);
        if (has_kv_l) { Kcur = ops::apply_hadamard_rot(ctx, Kcur, k_rot); }
    }
    if (has_kv_l) {
        if (v_rot) { Vcur = ops::apply_hadamard_rot(ctx, Vcur, v_rot); }
        ggml_tensor * kv_k = in.kv_p ? in.kv_p->k_layer(il, in.kv_p->default_exec_tier()) : in.kv_c->k_layer(il);
        ggml_tensor * kv_v = in.kv_p ? in.kv_p->v_layer(il, in.kv_p->default_exec_tier()) : in.kv_c->v_layer(il);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_k, ggml_view_2d(ctx, Kcur, hd_k * hkv_l, in.n_tokens, Kcur->nb[2], 0), layer_kv_idx));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_v, ggml_reshape_2d(ctx, Vcur, hd_v * hkv_l, in.n_tokens), layer_kv_idx));
    }

    ggml_tensor * q4 = ggml_view_4d(ctx, Qcur, Qcur->ne[0], Qcur->ne[1], in.n_tokens, 1,
                                    Qcur->nb[1], Qcur->nb[2], Qcur->nb[2] * in.n_tokens, 0);
    ggml_tensor * qp = ggml_permute(ctx, q4, 0, 2, 1, 3);
    ggml_tensor * kr = in.kv_p ? in.kv_p->build_k_read_view(ctx, il, in.kv_p->default_exec_tier(), layer_n_kv)
                               : in.kv_c->build_k_read_view(ctx, il, layer_n_kv);
    ggml_tensor * vr = in.kv_p ? in.kv_p->build_v_read_view(ctx, il, in.kv_p->default_exec_tier(), layer_n_kv)
                               : in.kv_c->build_v_read_view(ctx, il, layer_n_kv);
    ggml_tensor * kp = ggml_permute(ctx, kr, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx, vr, 0, 2, 1, 3);
    if (in.use_fa) {
        cur = ggml_flash_attn_ext(ctx, qp, kp, vp, layer_mask, kq_scale, 0.0f, arch.attn_logit_softcap);
        const int32_t fa_n_kv_max = (is_swa && arch.sliding_window > 0)
            ? static_cast<int32_t>(std::min<int64_t>(arch.sliding_window, layer_n_kv))
            : 0;
        ggml_flash_attn_ext_set_n_kv_max(cur, fa_n_kv_max);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        if (v_rot) { cur = ops::apply_hadamard_rot(ctx, cur, v_rot); }
        cur = ggml_reshape_2d(ctx, cur, hd_v * arch.n_head, in.n_tokens);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        if (arch.attn_logit_softcap > 0.0f) {
            kq = ops::build_softcap(ctx, ggml_scale(ctx, kq, kq_scale), arch.attn_logit_softcap);
            kq = ggml_soft_max_ext(ctx, kq, layer_mask, 1.0f, 0.0f);
        } else {
            kq = ggml_soft_max_ext(ctx, kq, layer_mask, kq_scale, 0.0f);
        }
        cur = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vp)), kq), 0, 2, 1, 3),
                           hd_v * arch.n_head, in.n_tokens);
    }
    cur = ggml_mul_mat(ctx, lw.wo, cur);
    if (lw.bo) { cur = ggml_add(ctx, cur, lw.bo); }
    if (lw.attn_post_norm) { cur = ops::build_norm(ctx, cur, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps); }
    ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
    emit_pp_io(ctx, gf, pp.buf, ffn_inp, pp.ffn_inp);
    if (!lw.ffn_gate_inp) {
        ggml_tensor * din = lw.ffn_norm
            ? ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps)
            : ffn_inp;
        emit_pp_io(ctx, gf, pp.buf, din, pp.moe_in);
        return;
    }

    ggml_tensor * moe_in = nullptr;
    ggml_tensor * logits = nullptr;
    if (in.is_g4) {
        moe_in = ops::build_norm(ctx, ffn_inp, lw.ffn_pre_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
        ggml_tensor * r_in = ggml_rms_norm(ctx, ffn_inp, arch.norm_eps);
        r_in = ggml_scale(ctx, r_in, 1.0f / std::sqrt(static_cast<float>(arch.n_embd)));
        r_in = ggml_mul(ctx, r_in, lw.ffn_gate_inp_s);
        logits = ggml_mul_mat(ctx, lw.ffn_gate_inp, r_in);
    } else {
        moe_in = lw.ffn_norm ? ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps) : ffn_inp;
        logits = ggml_mul_mat(ctx, lw.ffn_gate_inp, moe_in);
    }
    emit_pp_io(ctx, gf, pp.buf, moe_in, pp.moe_in);

    if (lw.ffn_gate_inp_b) { logits = ggml_add(ctx, logits, lw.ffn_gate_inp_b); }
    ggml_tensor * probs = nullptr;
    switch (arch.moe.gating) {
        case MoeGatingFunc::Softmax:       probs = ggml_soft_max(ctx, logits); break;
        case MoeGatingFunc::Sigmoid:       probs = ggml_sigmoid(ctx, logits); break;
        case MoeGatingFunc::SoftmaxWeight: probs = logits; break;
        case MoeGatingFunc::SqrtSoftplus:  probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits)); break;
    }
    ggml_tensor * sel = ggml_argsort_top_k(ctx, probs, in.n_used);
    ggml_tensor * p3 = ggml_reshape_3d(ctx, probs, 1, lw.ffn_gate_inp->ne[1], in.n_tokens);
    ggml_tensor * w = ggml_get_rows(ctx, p3, sel);
    ggml_tensor * w2 = ggml_reshape_2d(ctx, w, in.n_used, in.n_tokens);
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
    emit_pp_io(ctx, gf, pp.buf, sel, pp.topk);
    emit_pp_io(ctx, gf, pp.buf, w2, pp.weights);
}

ggml_tensor * build_pp_shared_ffn(
        ggml_context *            ctx,
        const NativeWeightModel & model,
        int32_t                   il,
        bool                      is_g4,
        const PpBuffers &         pp) {
    const auto & arch = model.arch();
    const auto & lw = model.layers()[static_cast<size_t>(il)];
    const bool has_g4 = is_g4 && lw.ffn_gate && lw.ffn_up && lw.ffn_down;
    const bool has_sh = !is_g4 && lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp;
    if (!has_g4 && !has_sh) { return nullptr; }
    ggml_tensor * mlp = nullptr;
    if (has_g4) {
        mlp = ops::build_norm(ctx, pp.ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps);
        mlp = ops::build_dense_ffn(ctx, mlp, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, arch.ffn_act, il);
        mlp = ops::build_norm(ctx, mlp, lw.ffn_post_norm_1, nullptr, arch.norm_kind, arch.norm_eps);
    } else {
        mlp = ops::build_dense_ffn(ctx, pp.moe_in, lw.ffn_gate_shexp, nullptr, lw.ffn_up_shexp, nullptr, lw.ffn_down_shexp, nullptr, arch.ffn_act, il);
        if (lw.ffn_gate_inp_shexp) {
            ggml_tensor * sg = ggml_sigmoid(ctx, ggml_mul_mat(ctx, lw.ffn_gate_inp_shexp, pp.moe_in));
            mlp = ggml_mul(ctx, mlp, sg);
        }
    }
    return mlp;
}

ggml_tensor * build_pp_post_combine(
        ggml_context *            ctx,
        const NativeWeightModel & model,
        int32_t                   il,
        bool                      is_g4,
        ggml_tensor *             moe_out,
        ggml_tensor *             mlp_out,
        ggml_tensor *             ffn_inp) {
    const auto & arch = model.arch();
    const auto & lw = model.layers()[static_cast<size_t>(il)];
    ggml_tensor * cur = nullptr;
    if (is_g4) {
        moe_out = ops::build_norm(ctx, moe_out, lw.ffn_post_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
        cur = ggml_add(ctx, mlp_out, moe_out);
    } else {
        cur = mlp_out ? ggml_add(ctx, moe_out, mlp_out) : moe_out;
    }
    if (lw.ffn_post_norm) {
        cur = ops::build_norm(ctx, cur, lw.ffn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
    }
    ggml_tensor * h_next = ggml_add(ctx, cur, ffn_inp);
    if (lw.layer_out_scale) {
        h_next = ggml_mul(ctx, h_next, lw.layer_out_scale);
    }
    return h_next;
}

ggml_tensor * build_pp_moe_on_tensors(
        ggml_context * ctx, ggml_tensor * moe_in, ggml_tensor * ids, ggml_tensor * weights,
        ggml_tensor * t_gu, ggml_tensor * t_g, ggml_tensor * t_u, ggml_tensor * t_d, ggml_tensor * t_ds,
        FfnActivation act_kind, int32_t n_embd, int32_t n_used, int32_t n_tokens) {
    ggml_tensor * cur3 = ggml_reshape_3d(ctx, moe_in, n_embd, 1, n_tokens);
    ggml_tensor * gate = nullptr, * up = nullptr;
    if (t_gu) {
        ggml_tensor * gu = ggml_mul_mat_id(ctx, t_gu, cur3, ids);
        const int64_t n_ff = gu->ne[0] / 2;
        gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
        up   = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
    } else {
        gate = ggml_mul_mat_id(ctx, t_g, cur3, ids);
        up   = ggml_mul_mat_id(ctx, t_u, cur3, ids);
    }
    ggml_tensor * act = ops::build_gated_activation(ctx, gate, up, act_kind);
    ggml_tensor * down = t_ds ? ggml_mul_mat_id_ext(ctx, t_d, act, ids, t_ds, nullptr) : ggml_mul_mat_id(ctx, t_d, act, ids);
    down = ggml_mul(ctx, down, ggml_reshape_3d(ctx, weights, 1, n_used, n_tokens));
    ggml_tensor * out = ggml_view_2d(ctx, down, n_embd, n_tokens, down->nb[2], 0);
    for (int32_t j = 1; j < n_used; ++j) {
        out = ggml_add(ctx, out, ggml_view_2d(ctx, down, n_embd, n_tokens, down->nb[2], static_cast<size_t>(j) * down->nb[1]));
    }
    return out;
}

bool run_gpu_graph(
        ggml_backend_t be,
        ggml_gallocr_t galloc,
        ggml_cgraph *  gf,
        uint64_t &     syncs,
        bool           sync_after,
        bool *         set_before_launch = nullptr,
        bool *         did_launch        = nullptr) {
    if (!ggml_gallocr_alloc_graph(galloc, gf)) { return false; }
    if (set_before_launch) { *set_before_launch = true; }
    if (did_launch) { *did_launch = true; }
    if (ggml_backend_graph_compute_async(be, gf) != GGML_STATUS_SUCCESS) { return false; }
    if (sync_after) {
        ggml_backend_synchronize(be);
        syncs++;
    }
    return true;
}

} // namespace

SplitPrefillResult MoESplitDecodeExecutor::run_prefill(
        int32_t                     n_tokens,
        int32_t                     n_kv,
        const int32_t *             positions,
        const int64_t *             kv_slots,
        const float *               embd_host_f32,
        const void *                mask_global,
        size_t                      mask_global_bytes,
        const void *                mask_swa,
        size_t                      mask_swa_bytes,
        const std::vector<int32_t> & out_ids,
        const NativeKvCache *       kv_contig,
        const PagedKvCache *        kv_paged,
        uint64_t                    step_id,
        bool                        want_gpu_argmax,
        float *                     logits_host_out,
        const std::atomic<bool> *   cancel_flag) {
    SplitPrefillResult res{};
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) {
        res.error = "concurrent decode-thread ownership violation in run_prefill";
        return res;
    }
    if (!ready_ || !cache_ || !cache_->active() || !gpu_dev_ || !gpu_backend_ || !cpu_backend_ || n_tokens <= 1) {
        res.fallback_monolithic = true;
        return res;
    }
    const bool can_hold_all = cache_->all_cached_groups_hold_all();
    if (!can_hold_all && n_tokens > 256) {
        res.fallback_monolithic = true;
        return res;
    }
    ExpertCache::ScopedDecodeOwner ec_owner = cache_->acquire_decode_owner();
    if (!ec_owner) {
        res.error = "concurrent decode-thread ownership violation in ExpertCache";
        return res;
    }

    const auto & arch = model_->arch();
    const bool swa_ring = !kv_paged && kv_contig && kv_contig->is_swa_ring_active();
    const int32_t n_kv_swa = swa_ring ? std::min<int32_t>(n_kv, kv_contig->swa_kv_capacity()) : n_kv;
    const ggml_type mask_t = use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(gpu_buft), 256u);
    const size_t nt = static_cast<size_t>(n_tokens);
    const size_t ne = static_cast<size_t>(n_embd_);
    const size_t nu = static_cast<size_t>(n_used_);
    const size_t mask_eb = use_flash_attn_ ? 2u : 4u;

    // Dynamic conservative VRAM check covering persistent IO, logits output, and FFN/attn scratch.
    int64_t max_q_dim = std::max<int64_t>(arch.n_embd, arch.n_head * arch.head_dim_k);
    int64_t max_ff = std::max<int64_t>(arch.n_embd * 4, arch.n_ff);
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        max_q_dim = std::max<int64_t>(max_q_dim, arch.n_head * arch.head_dim_k_at(il));
        const auto & lw = model_->layers()[static_cast<size_t>(il)];
        if (lw.ffn_gate) { max_ff = std::max<int64_t>(max_ff, lw.ffn_gate->ne[1]); }
        if (lw.ffn_down_exps) { max_ff = std::max<int64_t>(max_ff, lw.ffn_down_exps->ne[0]); }
    }
    const uint64_t logits_bytes = out_ids.empty()
        ? 0ULL
        : static_cast<uint64_t>(out_ids.size()) * static_cast<uint64_t>(n_vocab_) * sizeof(float);
    const uint64_t ffn_scratch = static_cast<uint64_t>(max_ff) * static_cast<uint64_t>(nu) * nt * 4ULL * 2ULL;
    const uint64_t attn_scratch =
        (static_cast<uint64_t>(max_q_dim) * 4ULL + static_cast<uint64_t>(std::max<int64_t>(1, arch.moe.n_expert)) * 4ULL) * nt;
    const uint64_t est_scratch = std::max<uint64_t>(ffn_scratch, attn_scratch) + static_cast<uint64_t>(ne) * nt * 8ULL;
    const uint64_t est_io =
        align_up_pp(ne * nt * 4u, align) * 6u +
        align_up_pp(nu * nt * 4u, align) * 2u +
        align_up_pp(static_cast<size_t>(n_kv) * nt * mask_eb, align) +
        align_up_pp(static_cast<size_t>(n_kv_swa) * nt * mask_eb, align) +
        align_up_pp(static_cast<size_t>(logits_bytes), align) +
        est_scratch +
        (4ULL << 20);
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(gpu_dev_, &free_vram, &total_vram);
    const uint64_t reserve_b = cache_->vram_reserve_bytes();
    if (total_vram > 0 && reserve_b > 0 &&
        (static_cast<uint64_t>(free_vram) <= reserve_b ||
         static_cast<uint64_t>(free_vram) - reserve_b < est_io)) {
        res.fallback_monolithic = true;
        return res;
    }

    // Z10B-21: reuse persistent prefill IO/scratch buffers across calls (grow only when needed).
    PpBuffers & pp = pp_scratch_;
    const bool shape_match =
        pp.ctx && pp.buf && pp.gpu_galloc && pp.cpu_galloc &&
        pp.shape_nt == n_tokens && pp.shape_nkv == n_kv && pp.shape_nkv_swa == n_kv_swa &&
        pp.shape_mask_t == mask_t && pp.shape_swa_l == has_swa_l_ && pp.shape_glob_l == has_global_l_;
    if (!shape_match) {
        if (pp.ctx) { ggml_free(pp.ctx); pp.ctx = nullptr; }
        pp.h_state = pp.ffn_inp = pp.moe_in = pp.topk = pp.weights = pp.mlp_out = nullptr;
        pp.hit_sum = pp.miss_sum = pp.pos = pp.kv_idx = pp.kv_idx_swa = pp.mask = pp.mask_swa = nullptr;
        pp.ctx = ggml_init({ggml_tensor_overhead() * 24u + 2048u, nullptr, true});
        if (!pp.ctx) { res.fallback_monolithic = true; return res; }
        pp.h_state  = ggml_new_tensor_2d(pp.ctx, GGML_TYPE_F32, n_embd_, n_tokens);
        pp.ffn_inp  = ggml_new_tensor_2d(pp.ctx, GGML_TYPE_F32, n_embd_, n_tokens);
        pp.moe_in   = ggml_new_tensor_2d(pp.ctx, GGML_TYPE_F32, n_embd_, n_tokens);
        pp.topk     = ggml_new_tensor_2d(pp.ctx, GGML_TYPE_I32, n_used_, n_tokens);
        pp.weights  = ggml_new_tensor_2d(pp.ctx, GGML_TYPE_F32, n_used_, n_tokens);
        pp.mlp_out  = ggml_new_tensor_2d(pp.ctx, GGML_TYPE_F32, n_embd_, n_tokens);
        pp.hit_sum  = ggml_new_tensor_2d(pp.ctx, GGML_TYPE_F32, n_embd_, n_tokens);
        pp.miss_sum = ggml_new_tensor_2d(pp.ctx, GGML_TYPE_F32, n_embd_, n_tokens);
        pp.pos      = ggml_new_tensor_1d(pp.ctx, GGML_TYPE_I32, n_tokens);
        pp.kv_idx   = ggml_new_tensor_1d(pp.ctx, GGML_TYPE_I64, n_tokens);
        if (has_swa_l_)    { pp.kv_idx_swa = ggml_new_tensor_1d(pp.ctx, GGML_TYPE_I64, n_tokens); }
        if (has_global_l_) { pp.mask       = ggml_new_tensor_4d(pp.ctx, mask_t, n_kv, n_tokens, 1, 1); }
        if (has_swa_l_)    { pp.mask_swa   = ggml_new_tensor_4d(pp.ctx, mask_t, n_kv_swa, n_tokens, 1, 1); }

        size_t io_cur = 0;
        auto plan_t = [&](ggml_tensor * t) -> size_t {
            if (!t) { return 0; }
            const size_t off = align_up_pp(io_cur, align);
            io_cur = off + ggml_backend_buft_get_alloc_size(gpu_buft, t);
            return off;
        };
        const size_t o_h   = plan_t(pp.h_state),  o_fi  = plan_t(pp.ffn_inp), o_mi  = plan_t(pp.moe_in);
        const size_t o_tk  = plan_t(pp.topk),     o_w   = plan_t(pp.weights), o_mlp = plan_t(pp.mlp_out);
        const size_t o_hs  = plan_t(pp.hit_sum),  o_ms  = plan_t(pp.miss_sum), o_pos = plan_t(pp.pos);
        const size_t o_ki  = plan_t(pp.kv_idx),   o_kis = plan_t(pp.kv_idx_swa);
        const size_t o_mg  = plan_t(pp.mask),     o_msw = plan_t(pp.mask_swa);

        if (!ensure_reusable_buft_buf(gpu_buft, pp.buf, pp.buf_cap, align_up_pp(io_cur, align), align)) {
            pp.release();
            res.fallback_monolithic = true;
            return res;
        }
        if (!pp.gpu_galloc) { pp.gpu_galloc = ggml_gallocr_new(gpu_buft); }
        if (!pp.cpu_galloc) { pp.cpu_galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type()); }
        if (!pp.gpu_galloc || !pp.cpu_galloc) {
            pp.release();
            res.fallback_monolithic = true;
            return res;
        }
        uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pp.buf));
        auto bind_t = [&](ggml_tensor * t, size_t off) -> bool {
            return !t || ggml_backend_tensor_alloc(pp.buf, t, base + off) == GGML_STATUS_SUCCESS;
        };
        if (!(bind_t(pp.h_state, o_h) && bind_t(pp.ffn_inp, o_fi) && bind_t(pp.moe_in, o_mi) &&
              bind_t(pp.topk, o_tk) && bind_t(pp.weights, o_w) && bind_t(pp.mlp_out, o_mlp) &&
              bind_t(pp.hit_sum, o_hs) && bind_t(pp.miss_sum, o_ms) && bind_t(pp.pos, o_pos) &&
              bind_t(pp.kv_idx, o_ki) && bind_t(pp.kv_idx_swa, o_kis) &&
              bind_t(pp.mask, o_mg) && bind_t(pp.mask_swa, o_msw))) {
            pp.release();
            res.fallback_monolithic = true;
            return res;
        }
        pp.shape_nt = n_tokens; pp.shape_nkv = n_kv; pp.shape_nkv_swa = n_kv_swa;
        pp.shape_mask_t = mask_t; pp.shape_swa_l = has_swa_l_; pp.shape_glob_l = has_global_l_;
    }

    if (cache_->num_groups() == 0) {
        res.fallback_monolithic = true;
        return res;
    }

    // Upload prompt embeddings, positions, KV slots, and masks once for the whole ubatch.
    ggml_backend_tensor_set(pp.h_state, embd_host_f32, 0, ne * nt * sizeof(float));
    ggml_backend_tensor_set(pp.pos, positions, 0, nt * sizeof(int32_t));
    ggml_backend_tensor_set(pp.kv_idx, kv_slots, 0, nt * sizeof(int64_t));
    if (pp.kv_idx_swa) {
        pp.swa_slots.resize(nt);
        for (size_t i = 0; i < nt; ++i) {
            pp.swa_slots[i] = swa_ring ? static_cast<int64_t>(kv_contig->swa_kv_slot(positions[i])) : kv_slots[i];
        }
        ggml_backend_tensor_set(pp.kv_idx_swa, pp.swa_slots.data(), 0, nt * sizeof(int64_t));
    }
    if (pp.mask && mask_global && mask_global_bytes > 0) {
        ggml_backend_tensor_set(pp.mask, mask_global, 0, mask_global_bytes);
    }
    if (pp.mask_swa && mask_swa && mask_swa_bytes > 0) {
        ggml_backend_tensor_set(pp.mask_swa, mask_swa, 0, mask_swa_bytes);
    }

    pp.h_topk.resize(nu * nt);
    auto & h_topk         = pp.h_topk;
    auto & h_weights      = pp.h_weights;
    auto & h_moe_in       = pp.h_moe_in;
    auto & h_miss_sum     = pp.h_miss_sum;
    auto & acquired_slots = pp.acquired_slots;
    auto & exp_slot_map   = pp.exp_slot_map;
    auto & uniq_miss      = pp.uniq_miss;
    acquired_slots.clear();
    acquired_slots.reserve(static_cast<size_t>(std::max<int64_t>(1, arch.moe.n_expert)));
    exp_slot_map.assign(static_cast<size_t>(arch.moe.n_expert), -1);
    uniq_miss.clear();

    bool kv_mutated = false;
    uint64_t syncs = 0;
    auto fail_pp = [&](bool aborted, const char * msg) -> SplitPrefillResult {
        if (kv_mutated && gpu_backend_) {
            ggml_backend_synchronize(gpu_backend_);
            syncs++;
        }
        if (!acquired_slots.empty()) {
            cache_->release_acquired_slots(acquired_slots.data(), static_cast<int32_t>(acquired_slots.size()),
                                           nullptr, step_id, /*gpu_work_submitted=*/false);
            acquired_slots.clear();
        }
        timers_.sync_calls += syncs;
        res.ok = false;
        res.aborted = aborted;
        res.kv_mutated = kv_mutated;
        res.fallback_monolithic = !kv_mutated && !aborted;
        res.sync_calls = syncs;
        res.error = msg;
        return res;
    };

    const bool all_res_hint = can_hold_all && (cache_->resident_slots() >= cache_->total_model_experts());
    bool all_layers_all_hit = true;
    PpPreInputs pre_in{n_tokens, n_kv, n_kv_swa, swa_ring, use_flash_attn_, is_gemma4_moe_, n_used_, kv_contig, kv_paged, &pp};

    for (int32_t il = 0; il < n_layers_; ++il) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return fail_pp(true, "split prefill cancelled");
        }
        const auto & lw = model_->layers()[static_cast<size_t>(il)];
        const bool is_dense = (static_cast<size_t>(il) < layer_is_dense_.size() && layer_is_dense_[static_cast<size_t>(il)] != 0);
        const ExpertLayerDisposition disp = cache_->layer_disposition(il);
        const int32_t gid = is_dense ? -1 : cache_->group_for_layer(il);
        const ExpertArenaTensors arena = (gid >= 0) ? cache_->arena_for_group(gid) : ExpertArenaTensors{};
        const bool layer_cached = !is_dense && disp == ExpertLayerDisposition::Cached && gid >= 0 &&
            arena.down && (arena.fused ? arena.gate_up != nullptr : (arena.gate != nullptr && arena.up != nullptr));
        const bool layer_gpu_direct = !is_dense && disp == ExpertLayerDisposition::AlreadyOnGpu;
        const bool layer_all_fill = layer_cached && cache_->layer_holds_all_experts(il);
        const int32_t layer_ne = is_dense ? 0 : static_cast<int32_t>(lw.ffn_gate_inp->ne[1]);
        const bool need_d2h = !is_dense && !layer_gpu_direct && !(layer_all_fill && all_res_hint);

        // 1. Pre-MoE attention + router on GPU.
        {
            const size_t cap = 256;
            const size_t meta = ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 12288;
            ggml_context * ctx = init_ctx_from_scratch(pp.meta_gpu, meta);
            if (!ctx) { return fail_pp(false, "pp pre_moe ctx alloc failed"); }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            build_pp_pre_moe(ctx, gf, *model_, il, pre_in);
            const bool ok = run_gpu_graph(gpu_backend_, pp.gpu_galloc, gf, syncs, /*sync_after=*/is_dense || layer_gpu_direct, &kv_mutated);
            if (!ok) { ggml_free(ctx); return fail_pp(false, "pp pre_moe gpu compute failed"); }
            if (!is_dense && !layer_gpu_direct) {
                ggml_backend_tensor_get_async(gpu_backend_, pp.topk, h_topk.data(), 0, nu * nt * sizeof(int32_t));
                if (need_d2h) {
                    h_weights.resize(nu * nt);
                    h_moe_in.resize(ne * nt);
                    ggml_backend_tensor_get_async(gpu_backend_, pp.weights, h_weights.data(), 0, nu * nt * sizeof(float));
                    ggml_backend_tensor_get_async(gpu_backend_, pp.moe_in, h_moe_in.data(), 0, ne * nt * sizeof(float));
                }
                ggml_backend_synchronize(gpu_backend_);
                syncs++;
            }
            ggml_free(ctx);
        }
        if (is_dense || layer_gpu_direct) {
            const size_t cap = static_cast<size_t>(160 + n_used_ * 4);
            ggml_context * ctx = init_ctx_from_scratch(pp.meta_gpu, ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 8192);
            if (!ctx) { return fail_pp(false, "pp dense/gpu-direct ctx alloc failed"); }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            ggml_tensor * h_next = nullptr;
            if (is_dense) {
                ggml_tensor * mlp = ops::build_dense_ffn(ctx, pp.moe_in, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b, lw.ffn_down, lw.ffn_down_b, arch.ffn_act, il);
                if (lw.ffn_post_norm) { mlp = ops::build_norm(ctx, mlp, lw.ffn_post_norm, nullptr, arch.norm_kind, arch.norm_eps); }
                h_next = ggml_add(ctx, mlp, pp.ffn_inp);
                if (lw.layer_out_scale) { h_next = ggml_mul(ctx, h_next, lw.layer_out_scale); }
            } else {
                ggml_tensor * moe_out = build_pp_moe_on_tensors(
                    ctx, pp.moe_in, pp.topk, pp.weights, lw.ffn_gate_up_exps, lw.ffn_gate_exps, lw.ffn_up_exps,
                    lw.ffn_down_exps, lw.ffn_down_exps_s, arch.ffn_act, n_embd_, n_used_, n_tokens);
                h_next = build_pp_post_combine(ctx, *model_, il, is_gemma4_moe_, moe_out,
                    build_pp_shared_ffn(ctx, *model_, il, is_gemma4_moe_, pp), pp.ffn_inp);
            }
            emit_pp_io(ctx, gf, pp.buf, h_next, pp.h_state);
            const bool ok = run_gpu_graph(gpu_backend_, pp.gpu_galloc, gf, syncs, /*sync_after=*/true);
            ggml_free(ctx);
            if (!ok) { return fail_pp(false, "pp dense/gpu-direct gpu compute failed"); }
            continue;
        }

        // 2. Acquire unique experts referenced in this layer (and cold-fill if group fits all).
        if (static_cast<int32_t>(exp_slot_map.size()) < layer_ne) { exp_slot_map.resize(static_cast<size_t>(layer_ne), -1); }
        std::fill_n(exp_slot_map.begin(), static_cast<size_t>(layer_ne), -1);
        acquired_slots.clear();
        uniq_miss.clear();
        if (layer_cached) {
            for (size_t i = 0; i < nu * nt; ++i) {
                const int32_t eid = h_topk[i];
                if (eid < 0 || eid >= layer_ne || exp_slot_map[static_cast<size_t>(eid)] != -1) { continue; }
                const int32_t sl = cache_->lookup_and_acquire(il, eid, true);
                if (sl >= 0) {
                    exp_slot_map[static_cast<size_t>(eid)] = sl;
                    acquired_slots.push_back(sl);
                } else {
                    exp_slot_map[static_cast<size_t>(eid)] = -2;
                    uniq_miss.push_back(eid);
                }
            }
            if (!uniq_miss.empty() && layer_all_fill) {
                (void)cache_->try_fill_free_slots_for_prefill(
                    il, uniq_miss.data(), static_cast<int32_t>(uniq_miss.size()), step_id);
                for (int32_t eid : uniq_miss) {
                    const int32_t sl = cache_->lookup_and_acquire(il, eid, true);
                    if (sl >= 0) {
                        exp_slot_map[static_cast<size_t>(eid)] = sl;
                        acquired_slots.push_back(sl);
                    }
                }
            }
        }

        // 3. Partition into hit/miss counts.
        int32_t n_hits = 0, n_misses = 0;
        for (size_t i = 0; i < nu * nt; ++i) {
            const int32_t eid = h_topk[i];
            if (layer_cached && eid >= 0 && eid < layer_ne && exp_slot_map[static_cast<size_t>(eid)] >= 0) { n_hits++; }
            else { n_misses++; }
        }
        res.hits += static_cast<uint64_t>(n_hits);
        res.misses += static_cast<uint64_t>(n_misses);

        if (n_misses == 0 && layer_cached) {
            // Fast all-hit GPU path: batched mul_mat_id straight on group arena + shared FFN + post_moe.
            pp.slot_ids.resize(nu * nt);
            auto & slot_ids = pp.slot_ids;
            for (size_t i = 0; i < nu * nt; ++i) {
                slot_ids[i] = static_cast<int32_t>(cache_->arena_slot_index(exp_slot_map[static_cast<size_t>(h_topk[i])]));
            }
            const size_t cap = static_cast<size_t>(160 + n_used_ * 4);
            const size_t meta = ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 8192;
            ggml_context * ctx = init_ctx_from_scratch(pp.meta_gpu, meta);
            if (!ctx) { return fail_pp(false, "pp all-hit ctx alloc failed"); }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            ggml_tensor * ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used_, n_tokens);
            const size_t ids_need = align_up_pp(ggml_backend_buft_get_alloc_size(gpu_buft, ids_t), align);
            if (!ensure_reusable_buft_buf(gpu_buft, pp.gpu_tmp_buf, pp.gpu_tmp_cap, ids_need, align) ||
                ggml_backend_tensor_alloc(pp.gpu_tmp_buf, ids_t, ggml_backend_buffer_get_base(pp.gpu_tmp_buf)) != GGML_STATUS_SUCCESS) {
                ggml_free(ctx);
                return fail_pp(false, "pp all-hit ids alloc failed");
            }
            ggml_backend_tensor_set(ids_t, slot_ids.data(), 0, nu * nt * sizeof(int32_t));

            ggml_tensor * moe_out = build_pp_moe_on_tensors(
                ctx, pp.moe_in, ids_t, pp.weights, arena.fused ? arena.gate_up : nullptr,
                arena.fused ? nullptr : arena.gate, arena.fused ? nullptr : arena.up,
                arena.down, arena.down_scale, arch.ffn_act, n_embd_, n_used_, n_tokens);
            ggml_tensor * h_next = build_pp_post_combine(
                ctx, *model_, il, is_gemma4_moe_, moe_out, build_pp_shared_ffn(ctx, *model_, il, is_gemma4_moe_, pp), pp.ffn_inp);
            emit_pp_io(ctx, gf, pp.buf, h_next, pp.h_state);
            bool launched = false;
            const bool ok = run_gpu_graph(gpu_backend_, pp.gpu_galloc, gf, syncs, /*sync_after=*/false, nullptr, &launched);
            if (!ok) {
                if (launched) { ggml_backend_synchronize(gpu_backend_); syncs++; }
                ggml_free(ctx);
                return fail_pp(false, "pp all-hit gpu compute failed");
            }
            cache_->release_acquired_slots(acquired_slots.data(), static_cast<int32_t>(acquired_slots.size()),
                                           nullptr, step_id, /*gpu_work_submitted=*/true);
            acquired_slots.clear();
            ggml_backend_synchronize(gpu_backend_);
            syncs++;
            ggml_free(ctx);
            continue;
        }

        // 4. Partial-hit path (zero -1 IDs for CUDA mmvq.cu!): compact hits on GPU + misses on CPU.
        all_layers_all_hit = false;
        if (!need_d2h) {
            h_weights.resize(nu * nt);
            h_moe_in.resize(ne * nt);
            ggml_backend_tensor_get(pp.weights, h_weights.data(), 0, nu * nt * sizeof(float));
            ggml_backend_tensor_get(pp.moe_in, h_moe_in.data(), 0, ne * nt * sizeof(float));
        }
        auto & hit_tok  = pp.hit_tok;  hit_tok.clear();  hit_tok.reserve(static_cast<size_t>(n_hits));
        auto & hit_slot = pp.hit_slot; hit_slot.clear(); hit_slot.reserve(static_cast<size_t>(n_hits));
        auto & hit_w    = pp.hit_w;    hit_w.clear();    hit_w.reserve(static_cast<size_t>(n_hits));
        auto & miss_tok = pp.miss_tok; miss_tok.clear(); miss_tok.reserve(static_cast<size_t>(n_misses));
        auto & miss_eid = pp.miss_eid; miss_eid.clear(); miss_eid.reserve(static_cast<size_t>(n_misses));
        auto & miss_w   = pp.miss_w;   miss_w.clear();   miss_w.reserve(static_cast<size_t>(n_misses));
        for (int32_t t = 0; t < n_tokens; ++t) {
            for (int32_t j = 0; j < n_used_; ++j) {
                const size_t idx = static_cast<size_t>(t) * nu + static_cast<size_t>(j);
                const int32_t eid = h_topk[idx];
                const float w = h_weights[idx];
                const int32_t sl = (layer_cached && eid >= 0 && eid < layer_ne) ? exp_slot_map[static_cast<size_t>(eid)] : -1;
                if (sl >= 0) {
                    hit_tok.push_back(t); hit_slot.push_back(static_cast<int32_t>(cache_->arena_slot_index(sl))); hit_w.push_back(w);
                } else {
                    miss_tok.push_back(t); miss_eid.push_back(eid); miss_w.push_back(w);
                }
            }
        }

        ggml_context * gpu_ctx = nullptr;
        auto release_gpu_ctx = [&]() {
            if (gpu_ctx) {
                if (overlap_cpu_gpu_) { ggml_backend_synchronize(gpu_backend_); syncs++; }
                ggml_free(gpu_ctx);
                gpu_ctx = nullptr;
            }
        };
        const bool has_sh = is_gemma4_moe_
            ? (lw.ffn_gate && lw.ffn_up && lw.ffn_down)
            : (lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp);
        if (n_hits > 0 || has_sh) {
            const size_t cap = 160;
            gpu_ctx = init_ctx_from_scratch(
                pp.meta_gpu, ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 8192);
            if (!gpu_ctx) { return fail_pp(false, "pp partial gpu ctx alloc failed"); }
            ggml_cgraph * gf = ggml_new_graph_custom(gpu_ctx, cap, false);
            if (has_sh) {
                ggml_tensor * mlp = build_pp_shared_ffn(gpu_ctx, *model_, il, is_gemma4_moe_, pp);
                emit_pp_io(gpu_ctx, gf, pp.buf, mlp, pp.mlp_out);
            }
            if (n_hits > 0) {
                ggml_tensor * htok_t = ggml_new_tensor_1d(gpu_ctx, GGML_TYPE_I32, n_hits);
                ggml_tensor * hid_t  = ggml_new_tensor_2d(gpu_ctx, GGML_TYPE_I32, 1, n_hits);
                ggml_tensor * hS_t   = ggml_new_tensor_2d(gpu_ctx, GGML_TYPE_F32, n_hits, n_tokens);
                const size_t s1 = align_up_pp(ggml_backend_buft_get_alloc_size(gpu_buft, htok_t), align);
                const size_t s2 = align_up_pp(ggml_backend_buft_get_alloc_size(gpu_buft, hid_t), align);
                const size_t s3 = align_up_pp(ggml_backend_buft_get_alloc_size(gpu_buft, hS_t), align);
                if (!ensure_reusable_buft_buf(gpu_buft, pp.gpu_tmp_buf, pp.gpu_tmp_cap, s1 + s2 + s3, align)) {
                    ggml_free(gpu_ctx); return fail_pp(false, "pp partial hit tmp alloc failed");
                }
                uint8_t * tb = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pp.gpu_tmp_buf));
                if (ggml_backend_tensor_alloc(pp.gpu_tmp_buf, htok_t, tb) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(pp.gpu_tmp_buf, hid_t,  tb + s1) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(pp.gpu_tmp_buf, hS_t,   tb + s1 + s2) != GGML_STATUS_SUCCESS) {
                    ggml_free(gpu_ctx);
                    return fail_pp(false, "pp partial hit tmp bind failed");
                }
                // Z10B-21: sparse O(n_hits) scatter reset + write on persistent buffer (zero allocs / zero full memset).
                const size_t hs_elems = static_cast<size_t>(n_hits) * nt;
                if (pp.hS.size() < hs_elems) { pp.hS.resize(hs_elems, 0.0f); }
                for (size_t zidx : pp.hS_nz_idx) {
                    if (zidx < pp.hS.size()) { pp.hS[zidx] = 0.0f; }
                }
                pp.hS_nz_idx.clear();
                pp.hS_nz_idx.reserve(static_cast<size_t>(n_hits));
                for (int32_t hi = 0; hi < n_hits; ++hi) {
                    const size_t flat = static_cast<size_t>(hit_tok[static_cast<size_t>(hi)]) * static_cast<size_t>(n_hits) + static_cast<size_t>(hi);
                    pp.hS[flat] = hit_w[static_cast<size_t>(hi)];
                    pp.hS_nz_idx.push_back(flat);
                }
                ggml_backend_tensor_set_async(gpu_backend_, htok_t, hit_tok.data(),  0, static_cast<size_t>(n_hits) * sizeof(int32_t));
                ggml_backend_tensor_set_async(gpu_backend_, hid_t,  hit_slot.data(), 0, static_cast<size_t>(n_hits) * sizeof(int32_t));
                ggml_backend_tensor_set_async(gpu_backend_, hS_t,   pp.hS.data(),    0, hs_elems * sizeof(float));

                ggml_tensor * b_hit = ggml_reshape_3d(gpu_ctx, ggml_get_rows(gpu_ctx, pp.moe_in, htok_t), n_embd_, 1, n_hits);
                ggml_tensor * gate = nullptr, * up = nullptr;
                if (arena.fused) {
                    ggml_tensor * gu = ggml_mul_mat_id(gpu_ctx, arena.gate_up, b_hit, hid_t);
                    const int64_t n_ff = gu->ne[0] / 2;
                    gate = ggml_view_3d(gpu_ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                    up   = ggml_view_3d(gpu_ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
                } else {
                    gate = ggml_mul_mat_id(gpu_ctx, arena.gate, b_hit, hid_t);
                    up   = ggml_mul_mat_id(gpu_ctx, arena.up,   b_hit, hid_t);
                }
                ggml_tensor * act = ops::build_gated_activation(gpu_ctx, gate, up, arch.ffn_act);
                ggml_tensor * down = arena.down_scale
                    ? ggml_mul_mat_id_ext(gpu_ctx, arena.down, act, hid_t, arena.down_scale, nullptr)
                    : ggml_mul_mat_id(gpu_ctx, arena.down, act, hid_t);
                ggml_tensor * d_t = ggml_cont(gpu_ctx, ggml_transpose(gpu_ctx, ggml_reshape_2d(gpu_ctx, down, n_embd_, n_hits)));
                ggml_tensor * hit_out = ggml_mul_mat(gpu_ctx, d_t, hS_t); // [n_embd, n_tokens]
                emit_pp_io(gpu_ctx, gf, pp.buf, hit_out, pp.hit_sum);
            }
            bool launched = false;
            if (!run_gpu_graph(gpu_backend_, pp.gpu_galloc, gf, syncs, /*sync_after=*/!overlap_cpu_gpu_, nullptr, &launched)) {
                if (launched) { ggml_backend_synchronize(gpu_backend_); syncs++; }
                ggml_free(gpu_ctx);
                return fail_pp(false, "pp partial gpu branch failed");
            }
        }

        // Run CPU compacted misses concurrently when overlap_cpu_gpu_ is enabled.
        h_miss_sum.assign(ne * nt, 0.0f);
        if (n_misses > 0) {
            ggml_context * cctx = init_ctx_from_scratch(
                pp.meta_cpu, ggml_tensor_overhead() * 96u + ggml_graph_overhead_custom(96, false) + 4096u);
            if (!cctx) {
                release_gpu_ctx();
                return fail_pp(false, "pp partial cpu ctx alloc failed");
            }
            ggml_cgraph * cgf = ggml_new_graph_custom(cctx, 96, false);
            ggml_tensor * c_in   = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, n_embd_, n_tokens);
            ggml_tensor * c_mtok = ggml_new_tensor_1d(cctx, GGML_TYPE_I32, n_misses);
            ggml_tensor * c_mid  = ggml_new_tensor_2d(cctx, GGML_TYPE_I32, 1, n_misses);
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
            const size_t c_in_bytes = ne * nt * sizeof(float);
            const size_t c_in_align = std::max<size_t>(ggml_backend_buft_get_alignment(cpu_buft), 64u);
            const bool c_in_aligned = (reinterpret_cast<uintptr_t>(h_moe_in.data()) % c_in_align) == 0u;
            ggml_backend_buffer_t c_in_alias = c_in_aligned
                ? ggml_backend_cpu_buffer_from_ptr(h_moe_in.data(), c_in_bytes)
                : nullptr;
            const bool c_in_aliased = c_in_alias &&
                (ggml_backend_tensor_alloc(c_in_alias, c_in, h_moe_in.data()) == GGML_STATUS_SUCCESS);
            if (!c_in_aliased && c_in_alias) {
                ggml_backend_buffer_free(c_in_alias);
                c_in_alias = nullptr;
                c_in->data = nullptr; c_in->buffer = nullptr;
            }
            const size_t c1 = c_in_aliased ? 0u : align_up_pp(ggml_backend_buft_get_alloc_size(cpu_buft, c_in), 64u);
            const size_t c2 = align_up_pp(ggml_backend_buft_get_alloc_size(cpu_buft, c_mtok), 64u);
            const size_t c3 = align_up_pp(ggml_backend_buft_get_alloc_size(cpu_buft, c_mid), 64u);
            if (!ensure_reusable_buft_buf(cpu_buft, pp.cpu_tmp_buf, pp.cpu_tmp_cap, c1 + c2 + c3, 64u)) {
                ggml_free(cctx);
                if (c_in_alias) { ggml_backend_buffer_free(c_in_alias); }
                release_gpu_ctx();
                return fail_pp(false, "pp partial cpu io alloc failed");
            }
            uint8_t * cb = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pp.cpu_tmp_buf));
            if ((!c_in_aliased && ggml_backend_tensor_alloc(pp.cpu_tmp_buf, c_in, cb) != GGML_STATUS_SUCCESS) ||
                ggml_backend_tensor_alloc(pp.cpu_tmp_buf, c_mtok, cb + c1) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(pp.cpu_tmp_buf, c_mid, cb + c1 + c2) != GGML_STATUS_SUCCESS) {
                ggml_free(cctx);
                if (c_in_alias) { ggml_backend_buffer_free(c_in_alias); }
                release_gpu_ctx();
                return fail_pp(false, "pp partial cpu io bind failed");
            }
            if (!c_in_aliased) { std::memcpy(c_in->data, h_moe_in.data(), c_in_bytes); }
            std::memcpy(c_mtok->data, miss_tok.data(), static_cast<size_t>(n_misses) * sizeof(int32_t));
            std::memcpy(c_mid->data, miss_eid.data(), static_cast<size_t>(n_misses) * sizeof(int32_t));
            ggml_tensor * b_miss = ggml_reshape_3d(cctx, ggml_get_rows(cctx, c_in, c_mtok), n_embd_, 1, n_misses);
            ggml_tensor * gate = nullptr, * up = nullptr;
            if (lw.ffn_gate_up_exps) {
                ggml_tensor * gu = ops::build_moe_proj_id(cctx, lw.ffn_gate_up_exps, lw.ffn_gate_up_exps_z40, b_miss, c_mid, nullptr, lw.ffn_gate_up_exps_z4k);
                const int64_t n_ff = gu->ne[0] / 2;
                gate = ggml_view_3d(cctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                up   = ggml_view_3d(cctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
            } else {
                gate = ops::build_moe_proj_id(cctx, lw.ffn_gate_exps, lw.ffn_gate_exps_z40, b_miss, c_mid, nullptr, lw.ffn_gate_exps_z4k);
                up   = ops::build_moe_proj_id(cctx, lw.ffn_up_exps,   lw.ffn_up_exps_z40,   b_miss, c_mid, nullptr, lw.ffn_up_exps_z4k);
            }
            ggml_tensor * act = ops::build_gated_activation(cctx, gate, up, arch.ffn_act);
            ggml_tensor * down = ops::build_moe_proj_id(cctx, lw.ffn_down_exps, lw.ffn_down_exps_z40, act, c_mid, lw.ffn_down_exps_s, lw.ffn_down_exps_z4k);
            ggml_build_forward_expand(cgf, down);
            const bool cok = ggml_gallocr_alloc_graph(pp.cpu_galloc, cgf) &&
                             (ggml_backend_graph_compute(cpu_backend_, cgf) == GGML_STATUS_SUCCESS);
            if (cok) {
                const float * dptr = static_cast<const float *>(down->data);
                for (int32_t m = 0; m < n_misses; ++m) {
                    const float w = miss_w[static_cast<size_t>(m)];
                    float * dst = h_miss_sum.data() + static_cast<size_t>(miss_tok[static_cast<size_t>(m)]) * ne;
                    const float * src = dptr + static_cast<size_t>(m) * ne;
                    for (size_t d = 0; d < ne; ++d) { dst[d] += w * src[d]; }
                }
            }
            ggml_free(cctx);
            if (c_in_alias) { ggml_backend_buffer_free(c_in_alias); }
            if (!cok) {
                release_gpu_ctx();
                return fail_pp(false, "pp partial cpu miss compute failed");
            }
        }

        if (!acquired_slots.empty()) {
            cache_->release_acquired_slots(acquired_slots.data(), static_cast<int32_t>(acquired_slots.size()),
                                           nullptr, step_id, /*gpu_work_submitted=*/true);
            acquired_slots.clear();
        }
        release_gpu_ctx();

        // Combine hit_sum + miss_sum + shared_ffn -> h_state for next layer.
        ggml_backend_tensor_set_async(gpu_backend_, pp.miss_sum, h_miss_sum.data(), 0, ne * nt * sizeof(float));
        {
            ggml_context * pctx = init_ctx_from_scratch(
                pp.meta_aux, ggml_tensor_overhead() * 64u + ggml_graph_overhead_custom(64, false) + 4096u);
            if (!pctx) { return fail_pp(false, "pp partial post ctx alloc failed"); }
            ggml_cgraph * pgf = ggml_new_graph_custom(pctx, 64, false);
            ggml_tensor * moe = (n_hits == 0) ? pp.miss_sum : ggml_add(pctx, pp.hit_sum, pp.miss_sum);
            ggml_tensor * mlp = has_sh ? pp.mlp_out : nullptr;
            ggml_tensor * h_next = build_pp_post_combine(pctx, *model_, il, is_gemma4_moe_, moe, mlp, pp.ffn_inp);
            emit_pp_io(pctx, pgf, pp.buf, h_next, pp.h_state);
            bool post_launched = false;
            const bool pok = run_gpu_graph(gpu_backend_, pp.gpu_galloc, pgf, syncs, /*sync_after=*/true, nullptr, &post_launched);
            if (!pok && post_launched) { ggml_backend_synchronize(gpu_backend_); syncs++; }
            ggml_free(pctx);
            if (!pok) { return fail_pp(false, "pp partial post compute failed"); }
        }
    }

    // 5. Final norm + lm_head (only for requested out_ids).
    if (!out_ids.empty()) {
        const int32_t n_out = static_cast<int32_t>(out_ids.size());
        const bool reuse_io_logits = (n_out == 1 && want_gpu_argmax && io_logits_ && io_argmax_ && io_logits_sum_);
        ggml_context * lctx = init_ctx_from_scratch(
            pp.meta_aux, ggml_tensor_overhead() * 64u + ggml_graph_overhead_custom(64, false) + 4096u);
        if (!lctx) { return fail_pp(false, "pp lm_head ctx alloc failed"); }
        ggml_cgraph * lgf = ggml_new_graph_custom(lctx, 64, false);
        ggml_tensor * oid_t = ggml_new_tensor_1d(lctx, GGML_TYPE_I32, n_out);
        const size_t obuf_need = align_up_pp(ggml_backend_buft_get_alloc_size(gpu_buft, oid_t), align);
        if (!ensure_reusable_buft_buf(gpu_buft, pp.gpu_tmp_buf, pp.gpu_tmp_cap, obuf_need, align) ||
            ggml_backend_tensor_alloc(pp.gpu_tmp_buf, oid_t, ggml_backend_buffer_get_base(pp.gpu_tmp_buf)) != GGML_STATUS_SUCCESS) {
            ggml_free(lctx);
            return fail_pp(false, "pp out_ids alloc failed");
        }
        ggml_backend_tensor_set(oid_t, out_ids.data(), 0, static_cast<size_t>(n_out) * sizeof(int32_t));
        ggml_tensor * hn = ggml_get_rows(lctx, pp.h_state, oid_t);
        hn = ops::build_norm(lctx, hn, model_->output_norm(), nullptr, arch.norm_kind, arch.norm_eps);
        ggml_tensor * lg = ggml_mul_mat(lctx, model_->output(), hn);
        if (model_->output_b()) { lg = ggml_add(lctx, lg, model_->output_b()); }
        if (arch.final_logit_softcap > 0.0f) { lg = ops::build_softcap(lctx, lg, arch.final_logit_softcap); }
        if (reuse_io_logits) {
            emit_pp_io(lctx, lgf, io_buf_, lg, io_logits_);
            emit_pp_io(lctx, lgf, io_buf_, ggml_argmax(lctx, lg), io_argmax_);
            emit_pp_io(lctx, lgf, io_buf_, ggml_sum_rows(lctx, lg), io_logits_sum_);
        } else {
            ggml_build_forward_expand(lgf, lg);
        }
        bool launched = false;
        const bool lok = run_gpu_graph(gpu_backend_, pp.gpu_galloc, lgf, syncs, /*sync_after=*/false, nullptr, &launched);
        if (!lok) {
            if (launched) { ggml_backend_synchronize(gpu_backend_); syncs++; }
            ggml_free(lctx);
            return fail_pp(false, "pp lm_head compute failed");
        }
        if (reuse_io_logits) {
            ggml_backend_tensor_get_async(gpu_backend_, io_argmax_, h_argmax_, 0, sizeof(int32_t));
            ggml_backend_tensor_get_async(gpu_backend_, io_logits_sum_, h_logits_sum_, 0, sizeof(float));
            ggml_backend_synchronize(gpu_backend_);
            syncs++;
            res.argmax_token = *h_argmax_;
            res.logits_sum = *h_logits_sum_;
        } else if (logits_host_out) {
            ggml_backend_synchronize(gpu_backend_);
            syncs++;
            ggml_backend_tensor_get(lg, logits_host_out, 0, static_cast<size_t>(n_out) * static_cast<size_t>(n_vocab_) * sizeof(float));
        } else {
            ggml_backend_synchronize(gpu_backend_);
            syncs++;
        }
        ggml_free(lctx);
    }

    timers_.sync_calls += syncs;
    res.ok = true;
    res.kv_mutated = kv_mutated;
    res.sync_calls = syncs;
    res.used_all_hit_fast = all_layers_all_hit;
    return res;
}

} // namespace zwaan::native
