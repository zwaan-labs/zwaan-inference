// Zwaan Native Full-Layer Multimodal Mixed-Embedding Execution (Wave 2.2 / D-ABI-2).
// Zero libmtmd / libllama / libgomp / libpython dependencies.
//
// Executes ALL transformer layers [0 .. arch.n_layers - 1] with full FFN/MoE,
// real NativeKvCache / PagedKvCache write & continuation, 3D M-RoPE (IMRoPE),
// DeepStack per-layer residual injections, persistent mllama visual cross-KV
// cross-attention, optional Chameleon VQ image-logit clamping, and full GPU/CPU
// ggml_backend_sched_t dispatch.

#include "zwaan_qwen2_runner.h"
#include "zwaan_arch_ops.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native {

namespace {

constexpr uint16_t kMixedMaskF16Zero   = 0x0000u;
constexpr uint16_t kMixedMaskF16NegInf = 0xFC00u;

uint64_t mixed_elapsed_us(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

void build_mixed_cross_attn(
        ggml_context *  ctx,
        ggml_tensor * & inpL,
        ggml_tensor *   cross_k,
        ggml_tensor *   cross_v,
        int64_t         n_embd,
        int64_t         n_tokens,
        int64_t         n_cross_tokens,
        int64_t         n_head_kv,
        int64_t         head_dim) {
    const int64_t kv_dim = n_head_kv * head_dim;
    ggml_tensor * q_src = (kv_dim == n_embd)
        ? inpL
        : ggml_view_2d(ctx, inpL, std::min(n_embd, kv_dim), n_tokens, inpL->nb[1], 0);
    if (q_src->ne[0] < kv_dim) {
        q_src = ggml_pad(ctx, q_src, static_cast<int>(kv_dim - q_src->ne[0]), 0, 0, 0);
    }
    ggml_tensor * qp = ggml_permute(ctx, ggml_reshape_4d(ctx, q_src, head_dim, n_head_kv, n_tokens, 1), 0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(ctx, ggml_reshape_4d(ctx, cross_k, head_dim, n_head_kv, n_cross_tokens, 1), 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx, ggml_reshape_4d(ctx, cross_v, head_dim, n_head_kv, n_cross_tokens, 1), 0, 2, 1, 3);
    ggml_tensor * kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, kp, qp), nullptr,
                                         1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vp)), kq);
    ggml_tensor * out = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), kv_dim, n_tokens);
    if (kv_dim > n_embd) {
        out = ggml_cont_2d(ctx, ggml_view_2d(ctx, out, n_embd, n_tokens, out->nb[1], 0), n_embd, n_tokens);
    } else if (kv_dim < n_embd) {
        out = ggml_pad(ctx, out, static_cast<int>(n_embd - kv_dim), 0, 0, 0);
    }
    inpL = ggml_add(ctx, inpL, out);
}

ggml_tensor * build_imrope_layer_attn(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        ggml_tensor *         cur,
        const LayerWeights &  lw,
        const ModelArchDesc & arch,
        int64_t               il,
        int32_t               n_tokens,
        ggml_tensor *         inp_pos_4,
        const int32_t         rsecs[4],
        ggml_tensor *         inp_kv_idxs,
        ggml_tensor *         layer_mask,
        ggml_tensor *         kv_k_dst,
        ggml_tensor *         kv_v_dst,
        ggml_tensor *         kv_k_read,
        ggml_tensor *         kv_v_read,
        ggml_tensor *         k_rot,
        ggml_tensor *         v_rot,
        bool                  use_flash_attn) {
    const int32_t layer_idx = static_cast<int32_t>(il);
    const int64_t hd_k      = arch.head_dim_k_at(il);
    const int64_t hd_v      = arch.head_dim_v_at(il);
    const int64_t n_head_l  = arch.head_at(il);
    const int64_t hkv_l     = arch.head_kv_at(il);
    const float   kq_scale  = arch.prescale_q ? 1.0f
        : ((arch.attn_scale > 0.0f) ? arch.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd_k))));
    const NormKind qk_nk    = arch.qk_norm_layer_norm ? NormKind::LayerNorm : arch.norm_kind;

    ggml_tensor * Qcur = ggml_mul_mat(ctx, lw.wq, cur);
    if (lw.bq) { Qcur = ggml_add(ctx, Qcur, lw.bq); }
    Qcur = ggml_reshape_3d(ctx, Qcur, hd_k, n_head_l, n_tokens);
    ggml_tensor * Kcur = ggml_mul_mat(ctx, lw.wk, cur);
    if (lw.bk) { Kcur = ggml_add(ctx, Kcur, lw.bk); }
    Kcur = ggml_reshape_3d(ctx, Kcur, hd_k, hkv_l, n_tokens);
    ggml_tensor * Vcur = lw.wv ? ggml_mul_mat(ctx, lw.wv, cur) : Kcur;
    if (lw.bv) { Vcur = ggml_add(ctx, Vcur, lw.bv); }

    if (arch.use_qk_norm && !arch.qk_norm_after_rope) {
        Qcur = ops::build_qk_norm(ctx, Qcur, lw.attn_q_norm, qk_nk, arch.norm_eps, hd_k, n_head_l, n_tokens, lw.attn_q_norm_b, arch.qk_norm_no_weight);
        Kcur = ops::build_qk_norm(ctx, Kcur, lw.attn_k_norm, qk_nk, arch.norm_eps, hd_k, hkv_l, n_tokens, lw.attn_k_norm_b, arch.qk_norm_no_weight);
    }
    if (arch.v_unscaled_rms_norm) {
        Vcur = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, Vcur, hd_v, hkv_l, n_tokens), arch.norm_eps);
    }
    if (arch.prescale_q) {
        Qcur = ggml_scale(ctx, Qcur, (arch.attn_scale > 0.0f) ? arch.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd_k))));
    }

    Qcur = ops::build_rope(ctx, Qcur, inp_pos_4, nullptr, RopeMode::Imrope, hd_k,
                           arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale, rsecs, &arch.rope_scaling);
    Kcur = ops::build_rope(ctx, Kcur, inp_pos_4, nullptr, RopeMode::Imrope, hd_k,
                           arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale, rsecs, &arch.rope_scaling);
    if (arch.use_qk_norm && arch.qk_norm_after_rope) {
        Qcur = ops::build_qk_norm(ctx, Qcur, lw.attn_q_norm, qk_nk, arch.norm_eps, hd_k, n_head_l, n_tokens, lw.attn_q_norm_b, arch.qk_norm_no_weight);
        Kcur = ops::build_qk_norm(ctx, Kcur, lw.attn_k_norm, qk_nk, arch.norm_eps, hd_k, hkv_l, n_tokens, lw.attn_k_norm_b, arch.qk_norm_no_weight);
    }

    if (k_rot) { Qcur = ops::apply_hadamard_rot(ctx, Qcur, k_rot); Kcur = ops::apply_hadamard_rot(ctx, Kcur, k_rot); }
    if (v_rot) { Vcur = ops::apply_hadamard_rot(ctx, Vcur, v_rot); }

    if (kv_k_dst && kv_v_dst) {
        ggml_tensor * k_flat = ggml_view_2d(ctx, Kcur, hd_k * hkv_l, n_tokens, Kcur->nb[2], 0);
        ggml_tensor * v_flat = ggml_is_contiguous(Vcur)
            ? ggml_reshape_2d(ctx, Vcur, hd_v * hkv_l, n_tokens)
            : ggml_cont_2d(ctx, Vcur, hd_v * hkv_l, n_tokens);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_k_dst, k_flat, inp_kv_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_v_dst, v_flat, inp_kv_idxs));
    }

    ggml_tensor * q4 = ggml_view_4d(ctx, Qcur, Qcur->ne[0], Qcur->ne[1], n_tokens, 1,
                                    Qcur->nb[1], Qcur->nb[2], Qcur->nb[2] * n_tokens, 0);
    ggml_tensor * q_perm = ggml_permute(ctx, q4, 0, 2, 1, 3);
    ggml_tensor * k_perm = ggml_permute(ctx, kv_k_read, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, kv_v_read, 0, 2, 1, 3);

    ggml_tensor * attn = nullptr;
    if (use_flash_attn) {
        attn = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm, layer_mask, kq_scale, 0.0f, arch.attn_logit_softcap);
        ggml_flash_attn_ext_set_n_kv_max(attn, 0);
        ggml_prec_set_acc(attn, GGML_PREC_F32);
        if (v_rot) { attn = ops::apply_hadamard_rot(ctx, attn, v_rot); }
        attn = ggml_reshape_2d(ctx, attn, hd_v * n_head_l, n_tokens);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        if (arch.attn_logit_softcap > 0.0f) { kq = ops::build_softcap(ctx, kq, arch.attn_logit_softcap); }
        kq = ggml_soft_max_ext(ctx, kq, layer_mask, kq_scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v_perm)), kq);
        attn = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd_v * n_head_l, n_tokens);
    }
    ggml_tensor * out = ggml_mul_mat(ctx, lw.wo, attn);
    if (lw.bo) { out = ggml_add(ctx, out, lw.bo); }
    ops::set_indexed_name(out, "attn_out", layer_idx);
    return out;
}

} // namespace

ExecResult Qwen2Runner::eval_mixed_embeddings(const MixedEmbeddingsInput & input) {
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) {
        return {ExecStatus::InternalError, "concurrent decode-thread ownership violation in eval_mixed_embeddings"};
    }
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated; destroy and recreate"};
    }
    if (!sched_) {
        return {ExecStatus::OutOfMemory, "compute scheduler not initialized"};
    }
    if (!has_kv_) {
        return {ExecStatus::Unsupported, "eval_mixed_embeddings requires a KV-backed decoder context"};
    }
    if (hidden_capture_enabled_) {
        return {ExecStatus::Unsupported, "hidden capture is unsupported in eval_mixed_embeddings"};
    }
    if (input.n_tokens <= 0 || !input.embeddings || !input.kv_positions || !input.tokens) {
        return {ExecStatus::InvalidArgument, "eval_mixed_embeddings requires n_tokens>0 and non-null tokens/embeddings/kv_positions"};
    }
    const auto & arch = model_->arch();
    const int32_t n_tokens = input.n_tokens;
    const int32_t seq_id   = input.seq_id;
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max) {
        return {ExecStatus::InvalidArgument, "seq_id out of range in eval_mixed_embeddings"};
    }
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (input.kv_positions[i] < 0) {
            return {ExecStatus::InvalidArgument, "negative kv_position in eval_mixed_embeddings"};
        }
    }

    // 1. Transactional KV cache reservation (identical contract to eval_ubatch).
    BatchKvPlan    plan{};
    PagedBatchPlan pplan{};
    std::vector<int32_t> seq_ids(static_cast<size_t>(n_tokens), seq_id);
    if (cfg_.paged_kv) {
        const PagedKvStatus pst = pkv_.prepare_batch_write(
            input.tokens, seq_ids.data(), input.kv_positions, static_cast<size_t>(n_tokens),
            pkv_.default_exec_tier(), pplan);
        if (pst != PagedKvStatus::Ok) {
            ExecStatus st = (pst == PagedKvStatus::OutOfMemory) ? ExecStatus::OutOfMemory
                          : (pst == PagedKvStatus::ContextOverflow) ? ExecStatus::ContextOverflow
                          : (pst == PagedKvStatus::Unsupported) ? ExecStatus::Unsupported
                          : ExecStatus::InvalidArgument;
            return {st, pplan.error.empty() ? paged_kv_status_name(pst) : pplan.error};
        }
    } else if (!kv_.prepare_batch_write(seq_ids.data(), input.kv_positions, static_cast<size_t>(n_tokens), plan)) {
        ExecStatus st = plan.overflow
            ? ((plan.error.find("KV pool capacity exhausted") != std::string::npos)
                ? ExecStatus::OutOfMemory : ExecStatus::ContextOverflow)
            : ExecStatus::InvalidArgument;
        return {st, plan.error};
    }

    bool plan_settled = false;
    auto abort_plan = [&]() {
        if (plan_settled) { return; }
        plan_settled = true;
        if (cfg_.paged_kv) { pkv_.abort_batch_write(pplan); }
        else               { kv_.abort_batch_write(plan); }
    };
    struct PlanGuard {
        bool & settled;
        std::function<void()> fn;
        ~PlanGuard() { if (!settled) { fn(); } }
    } plan_guard{plan_settled, abort_plan};

    const auto & plan_seq_ids   = cfg_.paged_kv ? pplan.seq_ids   : plan.seq_ids;
    const auto & plan_positions = cfg_.paged_kv ? pplan.positions : plan.positions;
    const auto & plan_kv_idxs   = cfg_.paged_kv ? pplan.kv_idxs   : plan.kv_idxs;
    const bool   use_gpu_fa     = cfg_.paged_kv && (pplan.exec_tier == KvTier::Gpu) && use_flash_attn_;
    const int32_t n_kv          = cfg_.paged_kv
        ? (use_gpu_fa ? std::min(pkv_.tier_slot_capacity(pplan.exec_tier), ((pplan.active_kv_pad + 255) / 256) * 256)
                      : pplan.active_kv_pad)
        : plan.active_kv_pad;

    // 2. Build full-layer compute graph (ALL layers + FFN/MoE + KV write + optional IMRoPE/DeepStack/Cross-KV).
    invalidate_cached_graph();
    release_last_temp_graph();
    invalidate_cached_mask();

    const size_t n_nodes_est = std::max<size_t>(4096u, static_cast<size_t>(arch.n_layers) * 96u + 512u);
    const size_t ctx_bytes   = ggml_tensor_overhead() * n_nodes_est + ggml_graph_overhead_custom(n_nodes_est, false) + (256ULL << 10);
    ggml_init_params gp{ctx_bytes, nullptr, /*no_alloc=*/true};
    ggml_context * gctx = ggml_init(gp);
    if (!gctx) { return {ExecStatus::OutOfMemory, "failed to allocate mixed embeddings ggml_context"}; }
    struct GctxGuard { ggml_context * c; ~GctxGuard() { if (c) { ggml_free(c); } } } gctx_guard{gctx};
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, n_nodes_est, false);

    const int64_t n_embd = arch.n_embd;
    const int64_t hd_k   = arch.head_dim_k;
    int32_t rsecs[4] = {0, 0, 0, 0};
    bool use_imrope = input.use_mrope && input.mrope_pos_4 != nullptr;
    if (use_imrope) {
        if (hd_k >= 8 && (hd_k % 8) == 0) {
            const int32_t half = static_cast<int32_t>(hd_k / 2);
            rsecs[0] = half / 2; rsecs[1] = half / 4; rsecs[2] = half - rsecs[0] - rsecs[1]; rsecs[3] = 0;
        } else {
            use_imrope = false;
        }
    }

    ggml_tensor * inp_embd = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_name(inp_embd, "inp_embd"); ggml_set_input(inp_embd);

    ggml_tensor * inp_pos_1d = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_pos_1d, "inp_pos"); ggml_set_input(inp_pos_1d);

    ggml_tensor * inp_pos_4 = nullptr;
    if (use_imrope) {
        inp_pos_4 = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tokens * 4);
        ggml_set_name(inp_pos_4, "inp_pos_imrope"); ggml_set_input(inp_pos_4);
    }

    ggml_tensor * inp_kv_idxs = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, n_tokens);
    ggml_set_name(inp_kv_idxs, "inp_kv_idxs"); ggml_set_input(inp_kv_idxs);

    const ggml_type mask_type = use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * inp_mask = ggml_new_tensor_4d(gctx, mask_type, n_kv, n_tokens, 1, 1);
    ggml_set_name(inp_mask, "KQ_mask"); ggml_set_input(inp_mask);

    const bool swa_ring = !cfg_.paged_kv && kv_.is_swa_ring_active();
    const int32_t n_kv_swa = swa_ring ? std::min<int32_t>(n_kv, kv_.swa_kv_capacity()) : n_kv;
    ggml_tensor * inp_kv_idxs_swa = nullptr;
    ggml_tensor * inp_mask_swa = nullptr;
    if (swa_ring) {
        inp_kv_idxs_swa = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, n_tokens);
        ggml_set_name(inp_kv_idxs_swa, "inp_kv_idxs_swa"); ggml_set_input(inp_kv_idxs_swa);
    }
    if (arch.any_swa_layer) {
        inp_mask_swa = ggml_new_tensor_4d(gctx, mask_type, n_kv_swa, n_tokens, 1, 1);
        ggml_set_name(inp_mask_swa, "KQ_mask_swa"); ggml_set_input(inp_mask_swa);
    }

    ggml_tensor * inp_out_id = nullptr;
    const int32_t n_out = input.compute_last_logits ? 1 : 0;
    if (n_out > 0) {
        inp_out_id = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_name(inp_out_id, "inp_out_id"); ggml_set_input(inp_out_id);
    }

    ggml_tensor * inp_ds = nullptr;
    if (input.deepstack && input.n_deepstack_layers > 0) {
        inp_ds = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd * input.n_deepstack_layers, n_tokens);
        ggml_set_name(inp_ds, "inp_deepstack"); ggml_set_input(inp_ds);
    }

    ggml_tensor * inp_ck = nullptr;
    ggml_tensor * inp_cv = nullptr;
    const bool has_cross = (input.cross_k && input.cross_v &&
                            input.n_cross_tokens > 0 && input.n_cross_head_kv > 0 && input.cross_head_dim > 0);
    if (has_cross) {
        const int64_t ckv_dim = static_cast<int64_t>(input.n_cross_head_kv) * static_cast<int64_t>(input.cross_head_dim);
        inp_ck = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ckv_dim, input.n_cross_tokens);
        inp_cv = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ckv_dim, input.n_cross_tokens);
        ggml_set_name(inp_ck, "inp_cross_k"); ggml_set_input(inp_ck);
        ggml_set_name(inp_cv, "inp_cross_v"); ggml_set_input(inp_cv);
    }

    ggml_tensor * inpL = inp_embd;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = model_->layers()[static_cast<size_t>(il)];
        const int32_t li = static_cast<int32_t>(il);
        const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                            arch.is_swa_layer[static_cast<size_t>(il)] != 0;
        const bool layer_is_ring = is_swa && swa_ring && kv_.layer_is_swa_ring(li);
        const int32_t layer_n_kv = layer_is_ring ? n_kv_swa : n_kv;
        ggml_tensor * layer_kv_idxs = layer_is_ring ? inp_kv_idxs_swa : inp_kv_idxs;
        ggml_tensor * layer_mask = is_swa ? inp_mask_swa : inp_mask;
        const bool has_kv_slot = (arch.kv_source_at(il) != -2);
        const bool is_parallel = arch.parallel_residual ||
                                 (arch.kind == ArchKind::StableLm && lw.ffn_norm == nullptr && !arch.norm_no_weight);
        ggml_tensor * inpSA = inpL;
        ggml_tensor * attn_norm_out = nullptr;
        if (lw.attn_norm != nullptr || arch.norm_no_weight) {
            attn_norm_out = ops::build_norm(gctx, inpL, lw.attn_norm, lw.attn_norm_b, arch.norm_kind, arch.norm_eps);
            ops::set_indexed_name(attn_norm_out, "attn_norm", li);
        }
        ggml_tensor * cur = attn_norm_out ? attn_norm_out : inpL;
        if (arch.is_mla_arch()) {
            cur = mla::build_mla_attention(
                gctx, gf, cur, lw, arch, inp_pos_1d, layer_kv_idxs, layer_mask,
                kv_k_layer(li), kv_v_layer(li), kv_build_k_read_view(gctx, li, layer_n_kv),
                kv_build_v_read_view(gctx, li, layer_n_kv), use_flash_attn_, n_tokens, li, lw.rope_freqs, nullptr);
        } else if (use_imrope && has_kv_slot && lw.wq != nullptr && lw.wk != nullptr && lw.wv != nullptr && !lw.wqkv_dense) {
            cur = build_imrope_layer_attn(
                gctx, gf, cur, lw, arch, il, n_tokens, inp_pos_4, rsecs, layer_kv_idxs, layer_mask,
                kv_k_layer(li), kv_v_layer(li),
                kv_build_k_read_view(gctx, li, layer_n_kv),
                kv_build_v_read_view(gctx, li, layer_n_kv),
                kv_k_rot_at(li), kv_v_rot_at(li), use_flash_attn_);
        } else {
            cur = ops::build_dense_layer_attn(
                gctx, gf, cur, lw, arch, il, is_swa, n_tokens, layer_n_kv, inp_pos_1d, layer_kv_idxs, layer_mask,
                has_kv_slot ? kv_k_layer(li) : nullptr, has_kv_slot ? kv_v_layer(li) : nullptr,
                has_kv_slot ? kv_build_k_read_view(gctx, li, layer_n_kv) : nullptr,
                has_kv_slot ? kv_build_v_read_view(gctx, li, layer_n_kv) : nullptr,
                has_kv_slot ? kv_k_rot_at(li) : nullptr, has_kv_slot ? kv_v_rot_at(li) : nullptr,
                lw.rope_freqs, nullptr, use_flash_attn_);
        }
        if (lw.attn_post_norm != nullptr && !arch.has_attn_post_norm_only && !arch.attn_post_norm_after_res) {
            cur = ops::build_norm(gctx, cur, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
        }

        // Full FFN / MoE block (parallel or sequential residual, matching zwaan_qwen2_graph.cpp).
        if (is_parallel) {
            ggml_tensor * ffn_in = (arch.parallel_uses_attn_norm || lw.ffn_norm == nullptr)
                ? (attn_norm_out ? attn_norm_out : inpSA)
                : ops::build_norm(gctx, inpSA, lw.ffn_norm, lw.ffn_norm_b, arch.norm_kind, arch.norm_eps);
            ggml_tensor * ffn_out = (lw.ffn_gate_inp != nullptr)
                ? ops::build_moe_ffn(gctx, gf, ffn_in, lw, arch.moe, arch.ffn_act, li)
                : ops::build_dense_ffn(gctx, ffn_in, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b,
                                       lw.ffn_down, lw.ffn_down_b, arch.ffn_act, li);
            ggml_tensor * comb = ggml_add(gctx, cur, ffn_out);
            if (arch.residual_scale != 1.0f) { comb = ggml_scale(gctx, comb, arch.residual_scale); }
            inpL = ggml_add(gctx, comb, inpSA);
        } else {
            if (arch.residual_scale != 1.0f) { cur = ggml_scale(gctx, cur, arch.residual_scale); }
            ggml_tensor * ffn_inp = ggml_add(gctx, cur, inpSA);
            ggml_tensor * ffn_in = ((arch.has_attn_post_norm_only || arch.attn_post_norm_after_res) && lw.attn_post_norm)
                ? ops::build_norm(gctx, ffn_inp, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps)
                : ((lw.ffn_norm != nullptr || arch.norm_no_weight)
                    ? ops::build_norm(gctx, ffn_inp, lw.ffn_norm, lw.ffn_norm_b, arch.norm_kind, arch.norm_eps)
                    : ffn_inp);
            ggml_tensor * ffn_out = (lw.ffn_gate_inp != nullptr)
                ? ops::build_moe_ffn(gctx, gf, ffn_in, lw, arch.moe, arch.ffn_act, li)
                : ops::build_dense_ffn(gctx, ffn_in, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b,
                                       lw.ffn_down, lw.ffn_down_b, arch.ffn_act, li);
            if (lw.ffn_post_norm != nullptr) {
                ffn_out = ops::build_norm(gctx, ffn_out, lw.ffn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
            }
            if (arch.residual_scale != 1.0f) { ffn_out = ggml_scale(gctx, ffn_out, arch.residual_scale); }
            inpL = ggml_add(gctx, ffn_out, ffn_inp);
        }
        if (inp_ds && il < input.n_deepstack_layers) {
            ggml_tensor * ds_l = ggml_cont(gctx, ggml_view_2d(
                gctx, inp_ds, n_embd, n_tokens, inp_ds->nb[1], static_cast<size_t>(il * n_embd) * sizeof(float)));
            inpL = ggml_add(gctx, inpL, ds_l);
        }
        if (lw.layer_out_scale) { inpL = ggml_mul(gctx, inpL, lw.layer_out_scale); }
        ops::set_indexed_name(inpL, "l_out", li);
    }

    if (has_cross) {
        build_mixed_cross_attn(gctx, inpL, inp_ck, inp_cv, n_embd, n_tokens,
                               input.n_cross_tokens, input.n_cross_head_kv, input.cross_head_dim);
    }

    ggml_tensor * logits = nullptr;
    if (n_out > 0) {
        ggml_tensor * last_h = ggml_get_rows(gctx, inpL, inp_out_id);
        if (model_->output_norm() != nullptr || arch.norm_no_weight) {
            last_h = ops::build_norm(gctx, last_h, model_->output_norm(), model_->output_norm_b(), arch.norm_kind, arch.norm_eps);
        }
        ggml_set_name(last_h, "result_norm");
        logits = ggml_mul_mat(gctx, model_->output(), last_h);
        if (model_->output_b()) { logits = ggml_add(gctx, logits, model_->output_b()); }
        if (arch.logit_scale != 1.0f) { logits = ggml_scale(gctx, logits, arch.logit_scale); }
        if (arch.final_logit_softcap > 0.0f) { logits = ops::build_softcap(gctx, logits, arch.final_logit_softcap); }
        ggml_set_name(logits, "result_output");
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
    } else {
        ggml_build_forward_expand(gf, inpL);
    }

    // 3. Allocate via runner scheduler (supports CPU & GPU backends seamlessly).
    set_cpu_threads((n_tokens > 1) ? cfg_.n_threads_batch : cfg_.n_threads, /*is_batch=*/n_tokens > 1);
    ggml_backend_sched_reset(sched_);
    if (gpu_backend_) {
        auto pin = [&](ggml_tensor * t) { if (t) { ggml_backend_sched_set_tensor_backend(sched_, t, gpu_backend_); } };
        pin(inp_embd); pin(inp_pos_1d); pin(inp_pos_4); pin(inp_kv_idxs);
        pin(inp_kv_idxs_swa); pin(inp_mask); pin(inp_mask_swa); pin(inp_out_id);
        pin(inp_ds); pin(inp_ck); pin(inp_cv);
    }
    if (!ggml_backend_sched_alloc_graph(sched_, gf)) {
        abort_plan();
        return {ExecStatus::OutOfMemory, "ggml_backend_sched_alloc_graph failed in eval_mixed_embeddings"};
    }

    // 4. Upload inputs via pinned host staging buffers.
    auto upload = [&](ggml_tensor * t, PinnedHostBuf & buf, const void * src, size_t nb) {
        if (!t || !t->buffer || nb == 0) { return; }
        buf.ensure_bytes(nb);
        std::memcpy(buf.data(), src, nb);
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched_, t);
        if (be && be == gpu_backend_ && buf.is_pinned()) {
            ggml_backend_tensor_set_async(be, t, buf.data(), 0, nb);
        } else {
            ggml_backend_tensor_set(t, buf.data(), 0, nb);
        }
    };
    upload(inp_embd, pinned_embd_, input.embeddings, static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd) * sizeof(float));
    upload(inp_pos_1d, pinned_pos_, plan_positions.data(), static_cast<size_t>(n_tokens) * sizeof(int32_t));
    if (inp_pos_4 && inp_pos_4->buffer) {
        const size_t pb = static_cast<size_t>(n_tokens) * 4u * sizeof(int32_t);
        // Use synchronous transfer to avoid aliasing pinned_pos_ with async inp_pos_1d H2D.
        ggml_backend_tensor_set(inp_pos_4, input.mrope_pos_4, 0, pb);
    }
    upload(inp_kv_idxs, pinned_kv_idxs_, plan_kv_idxs.data(), static_cast<size_t>(n_tokens) * sizeof(int64_t));
    if (inp_kv_idxs_swa) {
        std::vector<int64_t> swa_idxs(static_cast<size_t>(n_tokens));
        for (int32_t i = 0; i < n_tokens; ++i) { swa_idxs[static_cast<size_t>(i)] = kv_.swa_kv_slot(plan_positions[static_cast<size_t>(i)]); }
        upload(inp_kv_idxs_swa, pinned_kv_idxs_swa_, swa_idxs.data(), swa_idxs.size() * sizeof(int64_t));
    }
    if (inp_out_id) {
        const int32_t last_idx = n_tokens - 1;
        upload(inp_out_id, pinned_out_ids_, &last_idx, sizeof(int32_t));
    }
    if (inp_ds && inp_ds->buffer) {
        const size_t dsb = static_cast<size_t>(n_tokens) * static_cast<size_t>(input.n_deepstack_layers) * static_cast<size_t>(n_embd) * sizeof(float);
        ggml_backend_tensor_set(inp_ds, input.deepstack, 0, dsb);
    }
    if (has_cross && inp_ck && inp_ck->buffer && inp_cv && inp_cv->buffer) {
        const size_t ckvb = static_cast<size_t>(input.n_cross_tokens) * static_cast<size_t>(input.n_cross_head_kv) *
                            static_cast<size_t>(input.cross_head_dim) * sizeof(float);
        ggml_backend_tensor_set(inp_ck, input.cross_k, 0, ckvb);
        ggml_backend_tensor_set(inp_cv, input.cross_v, 0, ckvb);
    }

    auto fill_and_upload_mask = [&](ggml_tensor * target, PinnedHostBuf & buf, int64_t swa_w, int32_t eff_n_kv, bool use_ring) {
        if (!target || !target->buffer) { return; }
        const bool single_seq_fast = !cfg_.paged_kv && kv_.is_contiguous_single_seq();
        const size_t elems = static_cast<size_t>(eff_n_kv) * static_cast<size_t>(n_tokens);
        auto fill_row = [&](auto * row, auto zero_v, auto ninf_v, int32_t i) {
            const int32_t s_i = plan_seq_ids[static_cast<size_t>(i)];
            const int32_t p_i = plan_positions[static_cast<size_t>(i)];
            const int32_t p_min = (swa_w > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_w) + 1) : 0;
            if (cfg_.paged_kv) {
                std::fill_n(row, static_cast<size_t>(eff_n_kv), ninf_v);
                std::vector<uint32_t> slots;
                pkv_.seq_block_slots(s_i, slots);
                const uint32_t bs = pkv_.block_size();
                for (size_t lb = static_cast<size_t>(p_min) / bs; lb <= static_cast<size_t>(p_i) / bs && lb < slots.size(); ++lb) {
                    const uint32_t sl = slots[lb];
                    if (sl == std::numeric_limits<uint32_t>::max()) { continue; }
                    const int32_t b0 = static_cast<int32_t>(lb * bs);
                    const int32_t lo = static_cast<int32_t>(sl * bs) + std::max<int32_t>(0, p_min - b0);
                    const int32_t hi = std::min<int32_t>(static_cast<int32_t>(sl * bs) + std::min<int32_t>(static_cast<int32_t>(bs), p_i - b0 + 1), eff_n_kv);
                    for (int32_t c = lo; c < hi; ++c) { row[c] = zero_v; }
                }
            } else if (use_ring) {
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    const int32_t cp = kv_.swa_cell_pos(c);
                    row[c] = (cp >= 0 && cp >= p_min && cp <= p_i) ? zero_v : ninf_v;
                }
            } else if (single_seq_fast) {
                const int32_t lo = std::clamp(p_min, 0, eff_n_kv);
                const int32_t hi = std::clamp(p_i + 1, lo, eff_n_kv);
                std::fill_n(row, static_cast<size_t>(lo), ninf_v);
                std::fill_n(row + lo, static_cast<size_t>(hi - lo), zero_v);
                std::fill_n(row + hi, static_cast<size_t>(eff_n_kv - hi), ninf_v);
            } else {
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    const int32_t cs = kv_.cell_seq_id(c);
                    const int32_t cp = kv_.cell_pos(c);
                    row[c] = (cs == s_i && cp >= p_min && cp <= p_i) ? zero_v : ninf_v;
                }
            }
        };
        if (use_flash_attn_) {
            buf.ensure_bytes(elems * sizeof(uint16_t));
            uint16_t * mptr = buf.as<uint16_t>();
            for (int32_t i = 0; i < n_tokens; ++i) { fill_row(mptr + static_cast<size_t>(i) * eff_n_kv, kMixedMaskF16Zero, kMixedMaskF16NegInf, i); }
            ggml_backend_tensor_set(target, mptr, 0, elems * sizeof(uint16_t));
        } else {
            buf.ensure_bytes(elems * sizeof(float));
            float * mptr = buf.as<float>();
            for (int32_t i = 0; i < n_tokens; ++i) { fill_row(mptr + static_cast<size_t>(i) * eff_n_kv, 0.0f, -INFINITY, i); }
            ggml_backend_tensor_set(target, mptr, 0, elems * sizeof(float));
        }
    };
    fill_and_upload_mask(inp_mask, pinned_mask_, 0, n_kv, false);
    fill_and_upload_mask(inp_mask_swa, pinned_mask_swa_, arch.sliding_window, n_kv_swa, swa_ring);

    // 5. Execute compute graph + synchronize + copy logits + commit KV plan.
    const auto t0 = std::chrono::steady_clock::now();
    const enum ggml_status cst = ggml_backend_sched_graph_compute_async(sched_, gf);
    ggml_backend_sched_synchronize(sched_);
    stats_.sync_calls++;
    stats_.last_compute_us = mixed_elapsed_us(t0, std::chrono::steady_clock::now());
    stats_.last_eval_used_split_exec = false;
    stats_.last_sched_splits = ggml_backend_sched_get_n_splits(sched_);
    if (cst == GGML_STATUS_SUCCESS) {
        uint64_t ws_gpu = 0;
        if (gpu_backend_) {
            ws_gpu = ggml_backend_sched_get_buffer_size(sched_, gpu_backend_);
            stats_.compute_workspace_gpu = ws_gpu;
        }
        stats_.prefill_sched_splits = stats_.last_sched_splits;
        stats_.prefill_workspace_gpu = ws_gpu;
    }
    if (cst != GGML_STATUS_SUCCESS) {
        abort_plan();
        return {ExecStatus::InternalError, "ggml_backend_sched_graph_compute_async failed in eval_mixed_embeddings"};
    }

    if (logits && n_out > 0) {
        const size_t lb = static_cast<size_t>(arch.n_vocab) * sizeof(float);
        pinned_logits_.ensure_bytes(lb);
        ggml_backend_tensor_get(logits, pinned_logits_.data(), 0, lb);
        if (input.vq_mask_end > input.vq_mask_begin) {
            float * lp = pinned_logits_.as<float>();
            const int64_t beg = std::max<int64_t>(0, input.vq_mask_begin);
            const int64_t end = std::min<int64_t>(arch.n_vocab, input.vq_mask_end);
            for (int64_t i = beg; i < end; ++i) { lp[i] = -FLT_MAX; }
        }
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_  = true;
        n_outputs_          = 1;
        output_seq_ids_.assign(1, seq_id);
        stats_.last_n_outputs = 1;
    } else {
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_  = false;
        n_outputs_          = 0;
        output_seq_ids_.clear();
        stats_.last_n_outputs = 0;
    }

    if (cfg_.paged_kv) {
        pkv_.commit_batch_write(pplan);
        pkv_.release_exec_pins(pplan);
    } else {
        kv_.commit_batch_write(plan);
    }
    plan_settled = true;
    logits_generation_++;
    stats_.eval_prefill_calls++;
    stats_.tokens_prefilled += static_cast<uint64_t>(n_tokens);
    return {ExecStatus::Ok, {}};
}

} // namespace zwaan::native
