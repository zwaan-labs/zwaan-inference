// Shared backend, weight-upload, and MoE helpers for Z10F Wave 2.1 extension runners
// (encoder, encdec, diffusion). Zero llama.cpp / libggml-cpu link dependencies.
#pragma once

#include "zwaan_backend_loader.h"
#include "zwaan_gguf_loader.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace zwaan::native::ext {

struct PendingTensor {
    const TensorDesc * desc = nullptr;
    ggml_tensor *      t    = nullptr;
};

inline void set_backend_threads(ggml_backend_t be, int32_t n_threads) {
    if (!be || n_threads <= 0) { return; }
    using SetThreadsFn = void (*)(ggml_backend_t, int);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    if (!reg) { return; }
    auto fn = reinterpret_cast<SetThreadsFn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (fn) { fn(be, n_threads); }
}

inline ggml_backend_t init_ext_backend(int32_t n_gpu_layers, int32_t n_threads, std::string & err) {
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t dev = nullptr;
    if (n_gpu_layers > 0) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    }
    if (!dev) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (!dev) {
        err = "no GGML backend device available";
        return nullptr;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        err = "failed to initialize GGML backend device";
        return nullptr;
    }
    set_backend_threads(be, n_threads > 0 ? n_threads : 2);
    return be;
}

inline ggml_tensor * create_weight_tensor(
        ggml_context *               ctx,
        const NativeGgufModel &      gguf,
        const std::string &          name,
        bool                         required,
        std::vector<PendingTensor> & pending,
        uint64_t &                   total_bytes,
        std::string &                err) {
    const TensorDesc * td = gguf.find_tensor(name);
    if (!td) {
        if (required) { err = "missing required tensor '" + name + "'"; }
        return nullptr;
    }
    if (td->quant.type_id < 0 || td->quant.type_id >= GGML_TYPE_COUNT) {
        err = "unsupported dtype on tensor '" + name + "'";
        return nullptr;
    }
    if (td->n_dims == 0 || td->n_dims > 4) {
        err = "invalid rank on tensor '" + name + "'";
        return nullptr;
    }
    const auto gt = static_cast<ggml_type>(td->quant.type_id);
    if (!ggml_type_name(gt)) {
        err = "unknown ggml_type on tensor '" + name + "'";
        return nullptr;
    }
    int64_t ne[4] = {1, 1, 1, 1};
    for (uint32_t d = 0; d < td->n_dims; ++d) {
        if (td->ne[d] <= 0) { err = "non-positive dim on tensor '" + name + "'"; return nullptr; }
        ne[d] = td->ne[d];
    }
    ggml_tensor * t = ggml_new_tensor(ctx, gt, static_cast<int>(td->n_dims), ne);
    if (!t) { err = "ggml_new_tensor failed for '" + name + "'"; return nullptr; }
    ggml_set_name(t, name.c_str());
    const uint64_t nb = static_cast<uint64_t>(ggml_nbytes(t));
    if (td->nbytes != nb) {
        err = "byte size mismatch on tensor '" + name + "'";
        return nullptr;
    }
    if (total_bytes > std::numeric_limits<uint64_t>::max() - nb) {
        err = "weight byte size overflow";
        return nullptr;
    }
    total_bytes += nb;
    pending.push_back(PendingTensor{td, t});
    return t;
}

inline bool upload_pending_tensors(
        const NativeGgufModel &            gguf,
        const std::vector<PendingTensor> & pending,
        ggml_context *                     w_ctx,
        ggml_backend_t                     be,
        ggml_backend_buffer_t &            out_buf,
        std::string &                      err) {
    out_buf = ggml_backend_alloc_ctx_tensors(w_ctx, be);
    if (!out_buf) {
        err = "failed to allocate backend weight buffer";
        return false;
    }
    std::vector<uint8_t> scratch;
    for (const auto & p : pending) {
        if (!p.desc || !p.t) { continue; }
        const uint8_t * ptr = gguf.tensor_data(*p.desc);
        if (ptr) {
            ggml_backend_tensor_set(p.t, ptr, 0, static_cast<size_t>(p.desc->nbytes));
        } else {
            scratch.resize(static_cast<size_t>(p.desc->nbytes));
            auto lr = gguf.read_tensor_bytes(*p.desc, scratch.data(), scratch.size());
            if (!lr.ok()) { err = lr.message; return false; }
            ggml_backend_tensor_set(p.t, scratch.data(), 0, scratch.size());
        }
    }
    return true;
}

inline ggml_tensor * build_ext_softmax_moe(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  cur,
        ggml_tensor *  gate_inp,
        ggml_tensor *  gate_exps,
        ggml_tensor *  up_exps,
        ggml_tensor *  down_exps,
        int64_t        n_expert,
        int64_t        n_used,
        bool           gelu_if_ungated) {
    const int64_t n_embd = cur->ne[0];
    const int64_t n_tok  = cur->ne[1];
    ggml_tensor * logits = ggml_mul_mat(ctx, gate_inp, cur);
    ggml_tensor * probs  = ggml_soft_max(ctx, logits);
    ggml_tensor * topk   = ggml_argsort_top_k(ctx, probs, static_cast<int>(n_used));
    ggml_build_forward_expand(gf, topk);
    ggml_tensor * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tok), topk);
    ggml_tensor * w2 = ggml_reshape_2d(ctx, w, n_used, n_tok);
    ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
    w = ggml_reshape_3d(ctx, ggml_div(ctx, w2, ws), 1, n_used, n_tok);

    ggml_tensor * cur3 = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tok);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, up_exps, cur3, topk);
    ggml_tensor * h = gate_exps
        ? ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, gate_exps, cur3, topk), up)
        : (gelu_if_ungated ? ggml_gelu(ctx, up) : ggml_silu(ctx, up));
    ggml_tensor * y = ggml_mul(ctx, ggml_mul_mat_id(ctx, down_exps, h, topk), w);
    ggml_tensor * out = ggml_cont(ctx, ggml_view_2d(ctx, y, n_embd, n_tok, y->nb[2], 0));
    for (int64_t k = 1; k < n_used; ++k) {
        out = ggml_add(ctx, out, ggml_view_2d(ctx, y, n_embd, n_tok, y->nb[2], static_cast<size_t>(k) * y->nb[1]));
    }
    return out;
}

inline ggml_tensor * build_ext_eval_graph(
        ggml_context * gctx,
        ggml_cgraph *  gf,
        ggml_backend_t be,
        ggml_gallocr_t & out_alloc) {
    (void)gctx;
    out_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!out_alloc || !ggml_gallocr_alloc_graph(out_alloc, gf)) {
        if (out_alloc) { ggml_gallocr_free(out_alloc); out_alloc = nullptr; }
        return nullptr;
    }
    return ggml_graph_node(gf, ggml_graph_n_nodes(gf) - 1);
}

inline bool compute_graph_with_alloc(ggml_backend_t be, ggml_cgraph * gf, ggml_gallocr_t alloc) {
    if (!be || !gf || !alloc) { return false; }
    return ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
}

inline void add_mask_pad_cols(float * mask, int32_t n_tok, int32_t n_heads, const uint8_t * attn_mask) {
    if (!attn_mask || !mask) { return; }
    for (int32_t h = 0; h < n_heads; ++h) {
        float * sl = mask + static_cast<size_t>(h) * static_cast<size_t>(n_tok) * static_cast<size_t>(n_tok);
        for (int32_t q = 0; q < n_tok; ++q) {
            for (int32_t k = 0; k < n_tok; ++k) {
                if (attn_mask[k] == 0u) {
                    sl[static_cast<size_t>(q) * static_cast<size_t>(n_tok) + static_cast<size_t>(k)] = -INFINITY;
                }
            }
        }
    }
}

} // namespace zwaan::native::ext
