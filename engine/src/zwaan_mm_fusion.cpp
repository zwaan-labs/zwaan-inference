// Zwaan Native Multimodal Sidecar: Fusion, 3D M-RoPE, Cross-KV, VQ, Gemma3n AltUp/PLE & Rollback (D-ABI-2).
// Zero libmtmd / libllama / libgomp / libpython dependencies (pure libggml).

#include "zwaan_mm_internal.h"
#include "zwaan_arch_ops.h"
#include "zwaan_native_abi_internal.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::mm {

using zwaan::native::ArchKind;
using zwaan::native::NormKind;
using zwaan::native::RopeMode;
namespace ops = zwaan::native::ops;

namespace {

struct GallocrGuard {
    ggml_gallocr_t g = nullptr;
    explicit GallocrGuard(ggml_backend_buffer_type_t buft) : g(ggml_gallocr_new(buft)) {}
    ~GallocrGuard() { if (g) { ggml_gallocr_free(g); } }
    GallocrGuard(const GallocrGuard &) = delete;
    GallocrGuard & operator=(const GallocrGuard &) = delete;
};

struct CtxGuard {
    ggml_context * c = nullptr;
    explicit CtxGuard(size_t bytes) {
        ggml_init_params p{bytes, nullptr, /*no_alloc=*/true};
        c = ggml_init(p);
    }
    ~CtxGuard() { if (c) { ggml_free(c); } }
    CtxGuard(const CtxGuard &) = delete;
    CtxGuard & operator=(const CtxGuard &) = delete;
};

MmResult fail_fus(zwaan_status_t st, const std::string & msg) {
    return MmResult{st, msg};
}

ggml_tensor * slice_3d_z(ggml_context * ctx, ggml_tensor * x, int64_t idx) {
    return ggml_view_2d(ctx, x, x->ne[0], x->ne[1], ggml_row_size(x->type, x->ne[0]),
                        static_cast<size_t>(idx) * static_cast<size_t>(x->ne[0] * x->ne[1]) * ggml_element_size(x));
}

ggml_tensor * gemma3n_magnitude(ggml_context * ctx, ggml_tensor * x) {
    return ggml_sqrt(ctx, ggml_scale_bias(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, x)), 1.0f, 1e-6f));
}

// Gemma3n AltUp/Laurel/MatFormer + multi-layer PLE block (matching llama.cpp src/models/gemma3n.cpp).
ggml_tensor * build_gemma3n_fusion_graph(
        ggml_context *            ctx,
        ggml_tensor *             inp_embd,      // [n_embd, n_total]
        ggml_tensor *             inp_ple_rows,  // [n_embd_altup * n_layers, n_total]
        const MmLoadedModel &     M,
        float                     eps) {
    const auto & c = M.cfg;
    const auto & g3 = M.gemma3n;
    const int64_t n_embd = inp_embd->ne[0];
    const int64_t n_tok = inp_embd->ne[1];
    const int64_t n_altup = c.n_altup;
    const int64_t i_act = c.i_altup_act;
    const int64_t n_ple = c.n_embd_altup;
    const int64_t n_layers = c.n_fusion_layers;

    if (n_layers <= 0 || g3.layers.empty() || !g3.altup_proj || !g3.altup_unembd_proj) {
        return inp_embd;
    }

    // 1. Project per-layer inputs [n_ple, n_tok, n_layers] (src/models/gemma3n.cpp:352-371).
    ggml_tensor * ple = ggml_reshape_3d(ctx, inp_ple_rows, n_ple, n_layers, n_tok);
    ple = ggml_scale(ctx, ple, std::sqrt(static_cast<float>(n_ple)));
    ggml_tensor * pproj = ggml_mul_mat(ctx, g3.per_layer_model_proj, inp_embd);
    pproj = ggml_scale(ctx, pproj, 1.0f / std::sqrt(static_cast<float>(n_embd)));
    pproj = ggml_reshape_3d(ctx, pproj, n_ple, n_layers, n_tok);
    pproj = ggml_mul(ctx, ggml_rms_norm(ctx, pproj, eps), g3.per_layer_proj_norm);
    ple = ggml_scale(ctx, ggml_add(ctx, pproj, ple), 1.0f / std::sqrt(2.0f));
    ple = ggml_cont(ctx, ggml_permute(ctx, ple, 0, 2, 1, 3)); // [n_ple, n_tok, n_layers]

    // 2. Magnitude-preserving AltUp stream expansion (src/models/gemma3n.cpp:121-130).
    ggml_tensor * target_mag = gemma3n_magnitude(ctx, inp_embd);
    ggml_tensor * rep = ggml_repeat_4d(ctx, inp_embd, n_embd, n_tok, n_altup - 1, 1);
    ggml_tensor * added = ggml_mul_mat(ctx, g3.altup_proj, rep);
    ggml_tensor * new_mag = gemma3n_magnitude(ctx, added);
    added = ggml_div(ctx, ggml_mul(ctx, added, target_mag), new_mag);
    ggml_tensor * inpL = ggml_concat(ctx, inp_embd, added, 2); // [n_embd, n_tok, n_altup]

    // 3. Per-layer AltUp predict -> Laurel -> MatFormer active residual -> AltUp correct -> PLE inject.
    for (int64_t il = 0; il < n_layers; ++il) {
        const auto & gl = g3.layers[static_cast<size_t>(il)];
        // altup_compute_router_modalities
        ggml_tensor * act_in = slice_3d_z(ctx, inpL, i_act);
        ggml_tensor * rn = ggml_scale(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, act_in, eps), gl.altup_router_norm),
                                      1.0f / static_cast<float>(n_embd));
        ggml_tensor * mod_p = ggml_tanh(ctx, ggml_mul_mat(ctx, gl.altup_router, rn));
        // altup_predict
        ggml_tensor * pc = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, gl.altup_predict_coef, mod_p), n_altup, n_altup, n_tok);
        ggml_tensor * cp = ggml_cont(ctx, ggml_permute(ctx, inpL, 1, 2, 0, 3));
        ggml_tensor * preds = ggml_add(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, cp, pc), 0, 2, 1, 3)), inpL);

        ggml_tensor * active = slice_3d_z(ctx, preds, i_act);
        // Laurel low-rank residual (src/models/gemma3n.cpp:375-383)
        ggml_tensor * laur = ggml_mul_mat(ctx, gl.laurel_r, ggml_mul_mat(ctx, gl.laurel_l, active));
        laur = ggml_add(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, laur, eps), gl.laurel_post_norm), active);
        ggml_tensor * activated = ggml_scale(ctx, ggml_add(ctx, active, laur), 1.0f / std::sqrt(2.0f));
        // MatFormer width slice gate (if active width < n_embd, mask tail cleanly)
        if (c.matformer_ff_dim > 0 && c.matformer_ff_dim < n_embd) {
            ggml_tensor * head = ggml_view_2d(ctx, activated, c.matformer_ff_dim, n_tok, activated->nb[1], 0);
            ggml_tensor * tail = ggml_scale(ctx, ggml_view_2d(ctx, activated, n_embd - c.matformer_ff_dim, n_tok,
                                                              activated->nb[1], static_cast<size_t>(c.matformer_ff_dim) * sizeof(float)), 0.0f);
            activated = ggml_concat(ctx, head, tail, 0);
        }

        // altup_correct
        ggml_tensor * rnc = ggml_scale(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, activated, eps), gl.altup_router_norm),
                                       1.0f / static_cast<float>(n_embd));
        ggml_tensor * mod_c = ggml_tanh(ctx, ggml_mul_mat(ctx, gl.altup_router, rnc));
        ggml_tensor * innov = ggml_sub(ctx, activated, active);
        ggml_tensor * cc = ggml_scale_bias(ctx, ggml_mul_mat(ctx, gl.altup_correct_coef, mod_c), 1.0f, 1.0f);
        cc = ggml_cont_3d(ctx, ggml_transpose(ctx, cc), 1, n_tok, n_altup);
        ggml_tensor * corrected = ggml_add(ctx, preds, ggml_mul(ctx, ggml_repeat_4d(ctx, innov, n_embd, n_tok, n_altup, 1), cc));

        // PLE injection into non-active AltUp streams (src/models/gemma3n.cpp:231-256).
        ggml_tensor * fp = ggml_mul(ctx, slice_3d_z(ctx, corrected, i_act), gl.altup_correct_scale);
        fp = ggml_gelu(ctx, ggml_mul_mat(ctx, gl.per_layer_inp_gate, fp));
        fp = ggml_mul(ctx, fp, slice_3d_z(ctx, ple, il));
        fp = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_mul_mat(ctx, gl.per_layer_proj, fp), eps), gl.per_layer_post_norm);
        ggml_tensor * s0 = slice_3d_z(ctx, corrected, 0);
        ggml_tensor * sr = ggml_view_3d(ctx, corrected, n_embd, n_tok, n_altup - 1,
                                        ggml_row_size(corrected->type, n_embd),
                                        ggml_row_size(corrected->type, n_embd * n_tok),
                                        static_cast<size_t>(n_embd * n_tok) * sizeof(float));
        inpL = ggml_concat(ctx, s0, ggml_add(ctx, sr, fp), 2);
    }

    // 4. Magnitude-preserving AltUp unembed merge (src/models/gemma3n.cpp:267-286).
    ggml_tensor * umag = gemma3n_magnitude(ctx, slice_3d_z(ctx, inpL, i_act));
    ggml_tensor * alt_s = ggml_view_3d(ctx, inpL, n_embd, n_tok, n_altup - 1,
                                       ggml_row_size(inpL->type, n_embd),
                                       ggml_row_size(inpL->type, n_embd * n_tok),
                                       static_cast<size_t>(n_embd * n_tok) * sizeof(float));
    ggml_tensor * un = ggml_mul_mat(ctx, g3.altup_unembd_proj, alt_s);
    un = ggml_div(ctx, ggml_mul(ctx, un, umag), gemma3n_magnitude(ctx, un));
    ggml_tensor * merged = slice_3d_z(ctx, inpL, 0);
    for (int64_t i = 0; i < n_altup - 1; ++i) {
        merged = ggml_add(ctx, merged, slice_3d_z(ctx, un, i));
    }
    return ggml_scale(ctx, merged, 1.0f / static_cast<float>(n_altup));
}

// Persistent mllama visual cross-attention: Q from text hidden [n_embd, n_tok], K/V from persistent cross-KV slab.
ggml_tensor * build_mllama_cross_attn(
        ggml_context * ctx,
        ggml_tensor *  hidden,    // [n_embd, n_tok]
        ggml_tensor *  cross_k,   // [n_head_kv * head_dim, n_vis]
        ggml_tensor *  cross_v,   // [n_head_kv * head_dim, n_vis]
        int64_t        n_head_kv,
        int64_t        head_dim) {
    const int64_t n_embd = hidden->ne[0];
    const int64_t n_tok = hidden->ne[1];
    const int64_t n_vis = cross_k->ne[1];
    const int64_t kv_dim = n_head_kv * head_dim;
    ggml_tensor * q_src = (kv_dim == n_embd)
        ? hidden
        : ggml_view_2d(ctx, hidden, std::min(n_embd, kv_dim), n_tok, hidden->nb[1], 0);
    if (q_src->ne[0] < kv_dim) {
        q_src = ggml_pad(ctx, q_src, static_cast<int>(kv_dim - q_src->ne[0]), 0, 0, 0);
    }
    ggml_tensor * q = ggml_permute(ctx, ggml_reshape_4d(ctx, q_src, head_dim, n_head_kv, n_tok, 1), 0, 2, 1, 3);
    ggml_tensor * k = ggml_permute(ctx, ggml_reshape_4d(ctx, cross_k, head_dim, n_head_kv, n_vis, 1), 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx, ggml_reshape_4d(ctx, cross_v, head_dim, n_head_kv, n_vis, 1), 0, 2, 1, 3);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ggml_tensor * kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), nullptr, scale, 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), kq);
    ggml_tensor * out = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), kv_dim, n_tok);
    if (kv_dim > n_embd) {
        out = ggml_cont_2d(ctx, ggml_view_2d(ctx, out, n_embd, n_tok, out->nb[1], 0), n_embd, n_tok);
    } else if (kv_dim < n_embd) {
        out = ggml_pad(ctx, out, static_cast<int>(n_embd - kv_dim), 0, 0, 0);
    }
    return ggml_add(ctx, hidden, out);
}

// Deterministic host token embedding lookup (real model tok_embd if bound, else sin/cos basis).
std::vector<float> lookup_token_embd_host(
        const zwaan::native::NativeWeightModel * wm,
        int32_t                                  token,
        int64_t                                  n_embd) {
    std::vector<float> out(static_cast<size_t>(n_embd), 0.0f);
    if (wm && wm->tok_embd()) {
        const ggml_tensor * te = wm->tok_embd();
        const int64_t row = std::clamp<int64_t>(token, 0, te->ne[1] - 1);
        const size_t row_bytes = ggml_row_size(te->type, te->ne[0]);
        const uint8_t * src = static_cast<const uint8_t *>(te->data) + static_cast<size_t>(row) * row_bytes;
        const int64_t copy_d = std::min<int64_t>(n_embd, te->ne[0]);
        if (te->type == GGML_TYPE_F32) {
            std::memcpy(out.data(), src, static_cast<size_t>(copy_d) * sizeof(float));
        } else {
            const ggml_type_traits * tr = ggml_get_type_traits(te->type);
            if (tr && tr->to_float) {
                std::vector<float> full(static_cast<size_t>(te->ne[0]));
                tr->to_float(src, full.data(), te->ne[0]);
                std::memcpy(out.data(), full.data(), static_cast<size_t>(copy_d) * sizeof(float));
            }
        }
        return out;
    }
    for (int64_t d = 0; d < n_embd; ++d) {
        const float freq = static_cast<float>(d + 1) / static_cast<float>(std::max<int64_t>(1, n_embd));
        out[static_cast<size_t>(d)] = 0.1f * std::sin(static_cast<float>(token + 1) * freq);
    }
    return out;
}

std::vector<float> lookup_gemma3n_ple_row(const MmLoadedModel & M, int32_t token_id, int64_t row_len) {
    std::vector<float> out(static_cast<size_t>(row_len), 0.0f);
    if (!M.gemma3n.per_layer_tok_embd) { return out; }
    const ggml_tensor * te = M.gemma3n.per_layer_tok_embd;
    const int64_t row = std::clamp<int64_t>(token_id, 0, te->ne[1] - 1);
    const size_t rb = static_cast<size_t>(row_len) * sizeof(float);
    ggml_backend_tensor_get(te, out.data(), static_cast<size_t>(row) * rb, rb);
    return out;
}

// Reconcile tracked media spans against live text KV length when zwaan_kv_rollback() ran on frozen ABI v1.
void reconcile_spans_with_ctx_kv(zwaan_mm_context_t * mm, zwaan_context_t * ctx, int32_t seq_id) {
    if (!mm || !ctx || !ctx->runner) { return; }
    const int32_t pos_max = ctx->runner->kv_pos_max(seq_id);
    // If KV has active tokens, n_past = pos_max + 1; if empty (pos_max < 0), only prune if prior eval occurred.
    const int32_t n_past = (pos_max >= 0) ? (pos_max + 1) : 0;
    if (pos_max >= 0) {
        rollback_media_spans_impl(mm, ctx, seq_id, n_past);
    }
}

} // namespace

std::vector<int32_t> generate_mrope_positions_thw(
        size_t                             n_tokens,
        const zwaan_media_embd_t * const * media_spans,
        const size_t *                     media_offsets,
        size_t                             n_media,
        int32_t                            pos_start) {
    std::vector<int32_t> thw;
    int32_t cur_t = pos_start;
    size_t tok_i = 0;
    for (size_t m = 0; m < n_media; ++m) {
        const size_t off = media_offsets[m];
        while (tok_i < off && tok_i < n_tokens) {
            thw.push_back(cur_t); thw.push_back(cur_t); thw.push_back(cur_t);
            cur_t++;
            tok_i++;
        }
        const zwaan_media_embd_t * sp = media_spans[m];
        if (!sp || sp->has_cross_kv) { continue; }
        const int32_t base_t = cur_t;
        int32_t max_delta = 0;
        if (sp->mrope_pos_thw.size() == static_cast<size_t>(sp->n_tokens) * 3u) {
            for (int32_t i = 0; i < sp->n_tokens; ++i) {
                const int32_t dt = sp->mrope_pos_thw[static_cast<size_t>(i) * 3u + 0u];
                const int32_t dh = sp->mrope_pos_thw[static_cast<size_t>(i) * 3u + 1u];
                const int32_t dw = sp->mrope_pos_thw[static_cast<size_t>(i) * 3u + 2u];
                thw.push_back(base_t + dt);
                thw.push_back(base_t + dh);
                thw.push_back(base_t + dw);
                max_delta = std::max(max_delta, std::max(dt, std::max(dh, dw)));
            }
            cur_t = base_t + max_delta + 1;
        } else {
            for (int32_t i = 0; i < sp->n_tokens; ++i) {
                thw.push_back(cur_t); thw.push_back(cur_t); thw.push_back(cur_t);
                cur_t++;
            }
        }
    }
    while (tok_i < n_tokens) {
        thw.push_back(cur_t); thw.push_back(cur_t); thw.push_back(cur_t);
        cur_t++;
        tok_i++;
    }
    return thw;
}

size_t rollback_media_spans_impl(
        zwaan_mm_context_t * mm,
        const void *         ctx_key,
        int32_t              seq_id,
        int32_t              n_past) {
    if (!mm) { return 0; }
    size_t removed = 0;
    auto it = mm->active_spans.begin();
    while (it != mm->active_spans.end()) {
        if (it->ctx_key == ctx_key && it->seq_id == seq_id && it->pos_end > n_past) {
            it = mm->active_spans.erase(it);
            removed++;
        } else {
            ++it;
        }
    }
    auto cit = mm->cross_kv_slots.begin();
    while (cit != mm->cross_kv_slots.end()) {
        if (cit->ctx_key == ctx_key && cit->seq_id == seq_id && cit->pos_end > n_past) {
            cit = mm->cross_kv_slots.erase(cit);
        } else {
            ++cit;
        }
    }
    mm->generation++;
    return removed;
}

MmResult eval_mixed_batch_fusion(
        zwaan_context_t *           ctx,
        const zwaan_mixed_batch_t & batch) {
    zwaan_mm_context_t * mm = batch.mm_ctx;
    if (!mm || !mm->model) {
        return fail_fus(ZWAAN_STATUS_INVALID_ARGUMENT, "zwaan_mixed_batch_t.mm_ctx is null or unloaded");
    }
    if (batch.n_tokens > 0 && !batch.tokens) {
        return fail_fus(ZWAAN_STATUS_INVALID_ARGUMENT, "tokens pointer is null with n_tokens > 0");
    }
    if (batch.n_media > 0 && (!batch.media_spans || !batch.media_offsets)) {
        return fail_fus(ZWAAN_STATUS_INVALID_ARGUMENT, "media_spans or media_offsets is null with n_media > 0");
    }
    if (batch.n_tokens == 0 && batch.n_media == 0) {
        return fail_fus(ZWAAN_STATUS_INVALID_ARGUMENT, "mixed batch is empty");
    }

    std::lock_guard<std::mutex> lk(mm->mu);
    const auto & M = *mm->model;
    const auto & c = M.cfg;
    const int32_t seq_id = batch.seq_id;
    const zwaan::native::NativeWeightModel * wm = (ctx && ctx->model) ? ctx->model->weights.get() : nullptr;

    // Auto-reconcile stale media spans if zwaan_kv_rollback() already truncated the frozen context KV cache.
    reconcile_spans_with_ctx_kv(mm, ctx, seq_id);

    // Validate offsets are non-decreasing and within [0, n_tokens].
    for (size_t m = 0; m < batch.n_media; ++m) {
        if (!batch.media_spans[m]) {
            return fail_fus(ZWAAN_STATUS_INVALID_ARGUMENT, "null media handle in media_spans");
        }
        if (batch.media_offsets[m] > batch.n_tokens) {
            return fail_fus(ZWAAN_STATUS_INVALID_ARGUMENT, "media_offset exceeds n_tokens");
        }
        if (m > 0 && batch.media_offsets[m] < batch.media_offsets[m - 1]) {
            return fail_fus(ZWAAN_STATUS_INVALID_ARGUMENT, "media_offsets must be non-decreasing");
        }
    }

    const int64_t n_embd = wm ? wm->arch().n_embd : c.n_embd_out;
    const int64_t n_vocab = wm ? wm->arch().n_vocab
                               : (M.fusion_lm_head ? M.fusion_lm_head->ne[1] : n_embd);

    // Build interleaved sequence embeddings (and track span boundaries, VQ IDs, DeepStack, cross-KV).
    std::vector<float> fused_embd;
    std::vector<float> fused_ds;
    std::vector<float> fused_ple;
    std::vector<int32_t> fused_tokens;
    const bool use_gemma3n_ple = (c.arch_kind == ArchKind::MmGemma3n &&
                                  M.gemma3n.per_layer_tok_embd != nullptr &&
                                  c.n_fusion_layers > 0 && c.n_embd_altup > 0);
    const int64_t ple_row_len = use_gemma3n_ple ? (c.n_embd_altup * c.n_fusion_layers) : 0;
    const int32_t max_ds = static_cast<int32_t>(c.n_deepstack_layers);

    std::vector<MmSpanRecord> new_spans;
    const bool use_cross_kv_mode = (c.fusion == ZWAAN_MM_FUSION_CROSS_KV) ||
                                   ((batch.flags & ZWAAN_MIXED_BATCH_FLAG_CROSS_KV) != 0);
    const bool use_vq_mode = (c.fusion == ZWAAN_MM_FUSION_VQ_DISCRETE) ||
                             ((batch.flags & ZWAAN_MIXED_BATCH_FLAG_VQ_DISCRETE) != 0);

    size_t tok_i = 0;
    int32_t cur_pos = batch.pos_start;
    auto push_text_tok = [&](int32_t tok) {
        auto emb = lookup_token_embd_host(wm, tok, n_embd);
        fused_embd.insert(fused_embd.end(), emb.begin(), emb.end());
        if (max_ds > 0) { fused_ds.resize(fused_ds.size() + static_cast<size_t>(max_ds * n_embd), 0.0f); }
        if (use_gemma3n_ple) {
            auto pr = lookup_gemma3n_ple_row(M, tok, ple_row_len);
            fused_ple.insert(fused_ple.end(), pr.begin(), pr.end());
        }
        fused_tokens.push_back(tok);
        cur_pos++;
    };

    for (size_t m = 0; m < batch.n_media; ++m) {
        while (tok_i < batch.media_offsets[m]) { push_text_tok(batch.tokens[tok_i++]); }
        const zwaan_media_embd_t * sp = batch.media_spans[m];
        if (sp->has_cross_kv || use_cross_kv_mode) {
            if (sp->has_cross_kv) {
                MmCrossKvSlot slot{};
                slot.ctx_key = ctx;
                slot.seq_id = seq_id;
                slot.pos_start = cur_pos;
                slot.pos_end = cur_pos + 1;
                slot.n_layers = sp->n_cross_layers;
                slot.n_tokens = sp->n_tokens;
                slot.n_head_kv = sp->n_cross_head_kv;
                slot.head_dim = sp->cross_head_dim;
                slot.k = sp->cross_k;
                slot.v = sp->cross_v;
                mm->cross_kv_slots.push_back(std::move(slot));
                new_spans.push_back(MmSpanRecord{ctx, seq_id, cur_pos, cur_pos + 1, sp->media_id, false, true, false});
            }
            continue;
        }
        const int32_t span_start = cur_pos;
        if (sp->is_vq_discrete && use_vq_mode && !sp->vq_token_ids.empty()) {
            for (size_t idx = 0; idx < sp->vq_token_ids.size(); ++idx) {
                const int32_t vid = sp->vq_token_ids[idx];
                // Inject discrete VQ token IDs alongside matching codebook embedding vector.
                std::vector<float> emb(static_cast<size_t>(n_embd), 0.0f);
                const int64_t copy_d = std::min<int64_t>(n_embd, sp->n_embd);
                if (idx * static_cast<size_t>(sp->n_embd) + static_cast<size_t>(copy_d) <= sp->data.size()) {
                    std::memcpy(emb.data(), sp->data.data() + idx * static_cast<size_t>(sp->n_embd),
                                static_cast<size_t>(copy_d) * sizeof(float));
                }
                fused_embd.insert(fused_embd.end(), emb.begin(), emb.end());
                if (use_gemma3n_ple) {
                    auto pr = lookup_gemma3n_ple_row(M, 0, ple_row_len);
                    fused_ple.insert(fused_ple.end(), pr.begin(), pr.end());
                }
                fused_tokens.push_back(vid);
                cur_pos++;
            }
        } else {
            const size_t base_floats = static_cast<size_t>(sp->n_tokens) * static_cast<size_t>(sp->n_embd);
            for (int32_t i = 0; i < sp->n_tokens; ++i) {
                std::vector<float> emb(static_cast<size_t>(n_embd), 0.0f);
                const int64_t copy_d = std::min<int64_t>(n_embd, sp->n_embd);
                std::memcpy(emb.data(), sp->data.data() + static_cast<size_t>(i) * static_cast<size_t>(sp->n_embd),
                            static_cast<size_t>(copy_d) * sizeof(float));
                fused_embd.insert(fused_embd.end(), emb.begin(), emb.end());
                if (max_ds > 0) {
                    for (int32_t ds_i = 0; ds_i < max_ds; ++ds_i) {
                        std::vector<float> dsv(static_cast<size_t>(n_embd), 0.0f);
                        const size_t ds_off = base_floats +
                                              static_cast<size_t>(ds_i) * base_floats +
                                              static_cast<size_t>(i) * static_cast<size_t>(sp->n_embd);
                        if (ds_off + static_cast<size_t>(copy_d) <= sp->data.size()) {
                            std::memcpy(dsv.data(), sp->data.data() + ds_off, static_cast<size_t>(copy_d) * sizeof(float));
                        }
                        fused_ds.insert(fused_ds.end(), dsv.begin(), dsv.end());
                    }
                }
                if (use_gemma3n_ple) {
                    // Multimodal tokens use padding token ID 0 (src/models/gemma3n.cpp:333).
                    auto pr = lookup_gemma3n_ple_row(M, 0, ple_row_len);
                    fused_ple.insert(fused_ple.end(), pr.begin(), pr.end());
                }
                fused_tokens.push_back(0);
                cur_pos++;
            }
        }
        new_spans.push_back(MmSpanRecord{
            ctx, seq_id, span_start, cur_pos, sp->media_id,
            !sp->mrope_pos_thw.empty(), false, sp->is_vq_discrete && use_vq_mode});
    }
    while (tok_i < batch.n_tokens) { push_text_tok(batch.tokens[tok_i++]); }

    const int32_t n_total = static_cast<int32_t>(fused_tokens.size());
    if (n_total <= 0) {
        return fail_fus(ZWAAN_STATUS_INVALID_ARGUMENT, "fused mixed batch produced zero tokens");
    }

    // Admission check for fusion scratch + persistent cross-KV bytes.
    uint64_t active_ckv_bytes = 0;
    for (const auto & slot : mm->cross_kv_slots) {
        active_ckv_bytes = mm_sat_add(active_ckv_bytes, mm_sat_mul(slot.k.size() + slot.v.size(), sizeof(float)));
    }
    const auto est = estimate_mm_memory(c, M.weight_bytes, 0, 0, 1, 0, n_total);
    const uint64_t need = mm_sat_add(est.weight_bytes, mm_sat_add(est.fusion_scratch_bytes, active_ckv_bytes));
    if (mm->max_media_vram_bytes > 0 && need > mm->max_media_vram_bytes) {
        return fail_fus(ZWAAN_STATUS_ADMISSION_REJECTED, "mixed batch fusion rejected: exceeds max_media_vram_bytes");
    }

    // Generate 3D M-RoPE (t, h, w) positions formatted for GGML_ROPE_TYPE_IMROPE.
    const auto mrope_thw = generate_mrope_positions_thw(
        batch.n_tokens, batch.media_spans, batch.media_offsets, batch.n_media, batch.pos_start);
    std::vector<int32_t> pos_imrope(static_cast<size_t>(n_total) * 4u, 0);
    for (int32_t i = 0; i < n_total; ++i) {
        if (static_cast<size_t>(i) * 3u + 2u < mrope_thw.size()) {
            pos_imrope[static_cast<size_t>(i)]                          = mrope_thw[static_cast<size_t>(i) * 3u + 0u];
            pos_imrope[static_cast<size_t>(n_total) + static_cast<size_t>(i)] = mrope_thw[static_cast<size_t>(i) * 3u + 1u];
            pos_imrope[static_cast<size_t>(2 * n_total) + static_cast<size_t>(i)] = mrope_thw[static_cast<size_t>(i) * 3u + 2u];
        } else {
            pos_imrope[static_cast<size_t>(i)] = batch.pos_start + i;
            pos_imrope[static_cast<size_t>(n_total) + static_cast<size_t>(i)] = batch.pos_start + i;
            pos_imrope[static_cast<size_t>(2 * n_total) + static_cast<size_t>(i)] = batch.pos_start + i;
        }
    }

    // Locate latest persistent cross-KV slot for this (ctx, seq_id) if mllama.
    const MmCrossKvSlot * active_ckv = nullptr;
    for (auto it = mm->cross_kv_slots.rbegin(); it != mm->cross_kv_slots.rend(); ++it) {
        if (it->ctx_key == ctx && it->seq_id == seq_id && !it->k.empty()) {
            active_ckv = &(*it);
            break;
        }
    }

    // Build and compute pure-libggml fusion forward graph!
    CtxGuard cg(16ULL << 20);
    if (!cg.c) { return fail_fus(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to create fusion graph context"); }
    ggml_context * gctx = cg.c;
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);

    ggml_tensor * inp_embd = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_total);
    ggml_set_name(inp_embd, "mm_inp_embd");
    ggml_set_input(inp_embd);

    ggml_tensor * inp_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_total * 4);
    ggml_set_name(inp_pos, "mm_inp_pos");
    ggml_set_input(inp_pos);

    ggml_tensor * inp_ds = nullptr;
    if (max_ds > 0 && !fused_ds.empty()) {
        inp_ds = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd * max_ds, n_total);
        ggml_set_name(inp_ds, "mm_inp_ds");
        ggml_set_input(inp_ds);
    }

    ggml_tensor * inp_ple = nullptr;
    if (use_gemma3n_ple) {
        inp_ple = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ple_row_len, n_total);
        ggml_set_name(inp_ple, "mm_inp_ple");
        ggml_set_input(inp_ple);
    }

    ggml_tensor * inp_ck = nullptr;
    ggml_tensor * inp_cv = nullptr;
    if (active_ckv) {
        const int64_t kv_dim = static_cast<int64_t>(active_ckv->n_head_kv) * static_cast<int64_t>(active_ckv->head_dim);
        inp_ck = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, kv_dim, active_ckv->n_tokens);
        inp_cv = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, kv_dim, active_ckv->n_tokens);
        ggml_set_name(inp_ck, "mm_cross_k"); ggml_set_input(inp_ck);
        ggml_set_name(inp_cv, "mm_cross_v"); ggml_set_input(inp_cv);
    }

    ggml_tensor * cur = inp_embd;
    const bool use_mrope = ((c.fusion == ZWAAN_MM_FUSION_MROPE_3D ||
                             c.fusion == ZWAAN_MM_FUSION_MROPE_3D_DEEPSTACK ||
                             (batch.flags & ZWAAN_MIXED_BATCH_FLAG_MROPE_3D) != 0));

    // Apply Gemma3n AltUp/Laurel/MatFormer + multi-layer PLE primitive stack.
    if (use_gemma3n_ple && inp_ple) {
        cur = build_gemma3n_fusion_graph(gctx, cur, inp_ple, M, c.norm_eps);
    }

    // TODO(W2): Wave 1 sidecar fallback executes at most 4 attention-only blocks on mm->cpu_backend
    // without FFN or persistent KV-cache write/continuation. Wire into Qwen2Runner::eval_mixed_embeddings()
    // in Wave 2 (all layers + FFN + KV cache + GPU) once arch-dense / arch-hybrid merge.
    if (wm && !wm->layers().empty()) {
        const auto & arch = wm->arch();
        const int64_t n_run = std::min<int64_t>(arch.n_layers, 4);
        ggml_tensor * inp_mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, n_total, n_total, 1, 1);
        ggml_set_name(inp_mask, "mm_causal_mask");
        ggml_set_input(inp_mask);
        std::vector<float> mask_data(static_cast<size_t>(n_total * n_total), 0.0f);
        for (int32_t q = 0; q < n_total; ++q) {
            for (int32_t k = q + 1; k < n_total; ++k) {
                mask_data[static_cast<size_t>(q * n_total + k)] = -INFINITY;
            }
        }
        int32_t rsecs[4] = {0, 0, 0, 0};
        const int64_t hd = arch.head_dim_k;
        const int64_t nh = arch.n_head;
        const int64_t nhkv = arch.n_head_kv;
        if (hd >= 8 && (hd % 8) == 0) {
            const int32_t half = static_cast<int32_t>(hd / 2);
            rsecs[0] = half / 2; rsecs[1] = half / 4; rsecs[2] = half - rsecs[0] - rsecs[1]; rsecs[3] = 0;
        }
        for (int64_t il = 0; il < n_run; ++il) {
            const auto & lw = wm->layers()[static_cast<size_t>(il)];
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo) { continue; }
            ggml_tensor * res = cur;
            ggml_tensor * hn = lw.attn_norm ? ops::build_norm(gctx, cur, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps) : cur;
            ggml_tensor * q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.wq, hn), hd, nh, n_total);
            ggml_tensor * k = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.wk, hn), hd, nhkv, n_total);
            ggml_tensor * v = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, lw.wv, hn), hd, nhkv, n_total);
            if (use_mrope && rsecs[0] > 0) {
                q = ops::build_rope(gctx, q, inp_pos, nullptr, RopeMode::Imrope, hd, arch.n_ctx_train,
                                    arch.rope_freq_base, arch.rope_freq_scale, rsecs);
                k = ops::build_rope(gctx, k, inp_pos, nullptr, RopeMode::Imrope, hd, arch.n_ctx_train,
                                    arch.rope_freq_base, arch.rope_freq_scale, rsecs);
            } else {
                q = ops::build_rope(gctx, q, ggml_view_1d(gctx, inp_pos, n_total, 0), nullptr, RopeMode::Neox, hd,
                                    arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale);
                k = ops::build_rope(gctx, k, ggml_view_1d(gctx, inp_pos, n_total, 0), nullptr, RopeMode::Neox, hd,
                                    arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale);
            }
            ggml_tensor * qp = ggml_permute(gctx, ggml_reshape_4d(gctx, q, hd, nh, n_total, 1), 0, 2, 1, 3);
            ggml_tensor * kp = ggml_permute(gctx, ggml_reshape_4d(gctx, k, hd, nhkv, n_total, 1), 0, 2, 1, 3);
            ggml_tensor * vp = ggml_permute(gctx, ggml_reshape_4d(gctx, v, hd, nhkv, n_total, 1), 0, 2, 1, 3);
            ggml_tensor * kq = ggml_soft_max_ext(gctx, ggml_mul_mat(gctx, kp, qp), inp_mask,
                                                 1.0f / std::sqrt(static_cast<float>(hd)), 0.0f);
            ggml_tensor * kqv = ggml_mul_mat(gctx, ggml_cont(gctx, ggml_transpose(gctx, vp)), kq);
            ggml_tensor * ao = ggml_mul_mat(gctx, lw.wo, ggml_cont_2d(gctx, ggml_permute(gctx, kqv, 0, 2, 1, 3), hd * nh, n_total));
            cur = ggml_add(gctx, res, ao);
            if (inp_ds && il < max_ds) {
                ggml_tensor * ds_l = ggml_cont(gctx, ggml_view_2d(gctx, inp_ds, n_embd, n_total, inp_ds->nb[1],
                                                                  static_cast<size_t>(il * n_embd) * sizeof(float)));
                cur = ggml_add(gctx, cur, ds_l);
            }
        }
        // Inject mask upload after gallocr below by saving mask tensor pointer via name lookup.
        ggml_build_forward_expand(gf, cur);
        if (active_ckv) {
            cur = build_mllama_cross_attn(gctx, cur, inp_ck, inp_cv, active_ckv->n_head_kv, active_ckv->head_dim);
        }
        ggml_tensor * last_h = ggml_cont(gctx, ggml_view_2d(gctx, cur, n_embd, 1, cur->nb[1],
                                                            static_cast<size_t>(n_total - 1) * cur->nb[1]));
        if (wm->output_norm()) {
            last_h = ops::build_norm(gctx, last_h, wm->output_norm(), nullptr, arch.norm_kind, arch.norm_eps);
        }
        ggml_tensor * logits = ggml_mul_mat(gctx, wm->output() ? wm->output() : wm->tok_embd(), last_h);
        ggml_set_name(logits, "mm_logits");
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        GallocrGuard gag(ggml_backend_get_default_buffer_type(mm->cpu_backend));
        if (!gag.g || !ggml_gallocr_alloc_graph(gag.g, gf)) {
            return fail_fus(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to allocate fusion graph");
        }
        ggml_backend_tensor_set(inp_embd, fused_embd.data(), 0, fused_embd.size() * sizeof(float));
        ggml_backend_tensor_set(inp_pos, pos_imrope.data(), 0, pos_imrope.size() * sizeof(int32_t));
        ggml_backend_tensor_set(inp_mask, mask_data.data(), 0, mask_data.size() * sizeof(float));
        if (inp_ds)  { ggml_backend_tensor_set(inp_ds, fused_ds.data(), 0, fused_ds.size() * sizeof(float)); }
        if (inp_ple) { ggml_backend_tensor_set(inp_ple, fused_ple.data(), 0, fused_ple.size() * sizeof(float)); }
        if (active_ckv) {
            const size_t kvb = static_cast<size_t>(active_ckv->n_head_kv * active_ckv->head_dim * active_ckv->n_tokens) * sizeof(float);
            ggml_backend_tensor_set(inp_ck, active_ckv->k.data(), 0, kvb);
            ggml_backend_tensor_set(inp_cv, active_ckv->v.data(), 0, kvb);
        }
        mm_set_cpu_threads(mm->cpu_backend, mm->n_threads);
        if (ggml_backend_graph_compute(mm->cpu_backend, gf) != GGML_STATUS_SUCCESS) {
            return fail_fus(ZWAAN_STATUS_INTERNAL_ERROR, "ggml_backend_graph_compute failed in fusion");
        }
        mm->last_logits.resize(static_cast<size_t>(n_vocab));
        ggml_backend_tensor_get(logits, mm->last_logits.data(), 0, mm->last_logits.size() * sizeof(float));
    } else {
        // Standalone sidecar fusion path (no text zwaan_context_t bound).
        if (inp_ds && max_ds > 0) {
            for (int32_t ds_i = 0; ds_i < max_ds; ++ds_i) {
                ggml_tensor * ds_l = ggml_cont(gctx, ggml_view_2d(gctx, inp_ds, n_embd, n_total, inp_ds->nb[1],
                                                                  static_cast<size_t>(ds_i * n_embd) * sizeof(float)));
                cur = ggml_add(gctx, cur, ds_l);
            }
        }
        if (active_ckv) {
            cur = build_mllama_cross_attn(gctx, cur, inp_ck, inp_cv, active_ckv->n_head_kv, active_ckv->head_dim);
        }
        if (use_mrope && n_embd >= 8 && (n_embd % 4) == 0) {
            const int64_t rdim = (n_embd >= 16) ? 16 : n_embd;
            int rsecs[GGML_MROPE_SECTIONS] = {static_cast<int>(rdim / 4), static_cast<int>(rdim / 4), 0, 0};
            rsecs[2] = static_cast<int>(rdim / 2) - rsecs[0] - rsecs[1];
            cur = ggml_reshape_2d(gctx,
                ggml_rope_multi(gctx, ggml_reshape_3d(gctx, cur, n_embd, 1, n_total), inp_pos, nullptr,
                                static_cast<int>(rdim), rsecs, GGML_ROPE_TYPE_IMROPE, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f),
                n_embd, n_total);
        }
        ggml_tensor * last_h = ggml_cont(gctx, ggml_view_2d(gctx, cur, n_embd, 1, cur->nb[1],
                                                            static_cast<size_t>(n_total - 1) * cur->nb[1]));
        if (M.fusion_out_norm) {
            last_h = ggml_mul(gctx, ggml_rms_norm(gctx, last_h, c.norm_eps), M.fusion_out_norm);
        }
        ggml_tensor * out_t = M.fusion_lm_head ? ggml_mul_mat(gctx, M.fusion_lm_head, last_h) : last_h;
        ggml_set_output(out_t);
        ggml_build_forward_expand(gf, out_t);

        GallocrGuard gag(ggml_backend_get_default_buffer_type(mm->cpu_backend));
        if (!gag.g || !ggml_gallocr_alloc_graph(gag.g, gf)) {
            return fail_fus(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to allocate standalone fusion graph");
        }
        ggml_backend_tensor_set(inp_embd, fused_embd.data(), 0, fused_embd.size() * sizeof(float));
        if (inp_pos->buffer) { ggml_backend_tensor_set(inp_pos, pos_imrope.data(), 0, pos_imrope.size() * sizeof(int32_t)); }
        if (inp_ds && inp_ds->buffer)   { ggml_backend_tensor_set(inp_ds, fused_ds.data(), 0, fused_ds.size() * sizeof(float)); }
        if (inp_ple && inp_ple->buffer) { ggml_backend_tensor_set(inp_ple, fused_ple.data(), 0, fused_ple.size() * sizeof(float)); }
        if (active_ckv) {
            const size_t kvb = static_cast<size_t>(active_ckv->n_head_kv * active_ckv->head_dim * active_ckv->n_tokens) * sizeof(float);
            ggml_backend_tensor_set(inp_ck, active_ckv->k.data(), 0, kvb);
            ggml_backend_tensor_set(inp_cv, active_ckv->v.data(), 0, kvb);
        }
        mm_set_cpu_threads(mm->cpu_backend, mm->n_threads);
        if (ggml_backend_graph_compute(mm->cpu_backend, gf) != GGML_STATUS_SUCCESS) {
            return fail_fus(ZWAAN_STATUS_INTERNAL_ERROR, "ggml_backend_graph_compute failed in standalone fusion");
        }
        mm->last_logits.resize(static_cast<size_t>(ggml_nelements(out_t)));
        ggml_backend_tensor_get(out_t, mm->last_logits.data(), 0, mm->last_logits.size() * sizeof(float));
    }

    // Chameleon text-only decoding suppresses discrete image VQ token logits (src/models/chameleon.cpp:180-189).
    if (use_vq_mode && c.vq_codebook_size > 0) {
        const size_t img_beg = static_cast<size_t>(std::max<int64_t>(0, c.vq_token_offset));
        const size_t img_end = std::min(mm->last_logits.size(),
                                        img_beg + static_cast<size_t>(c.vq_codebook_size));
        for (size_t i = img_beg; i < img_end; ++i) {
            mm->last_logits[i] = -FLT_MAX;
        }
    }

    // Verify outputs finite (allowing -FLT_MAX on masked chameleon VQ logits).
    for (float v : mm->last_logits) {
        if (!std::isfinite(v)) {
            return fail_fus(ZWAAN_STATUS_INTERNAL_ERROR, "non-finite output logits in zwaan_eval_mixed_batch");
        }
    }

    if (batch.out_logits) {
        if (batch.out_logits_len < mm->last_logits.size()) {
            return fail_fus(ZWAAN_STATUS_BUFFER_TOO_SMALL, "out_logits_len smaller than output logits");
        }
        std::memcpy(batch.out_logits, mm->last_logits.data(), mm->last_logits.size() * sizeof(float));
    }

    for (const auto & sr : new_spans) {
        mm->active_spans.push_back(sr);
    }
    mm->generation++;
    return {};
}

} // namespace zwaan::mm
