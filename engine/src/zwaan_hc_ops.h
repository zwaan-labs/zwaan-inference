#pragma once
// Zwaan Reusable Hyper-Connection Primitives (iHC & mHC / Sinkhorn).
// Zero llama.cpp dependencies (pure libggml compute ops).
// Grounded in llama.cpp v240 deepseek4.cpp (mHC Sinkhorn) and hy-v4-flash.cpp (iHC).

#include "ggml.h"

#include <cstdint>

namespace zwaan::native::hc {

struct HcPreOut {
    ggml_tensor * reduced = nullptr; // [n_embd, n_tokens]
    ggml_tensor * post    = nullptr; // [hc, n_tokens]
    ggml_tensor * comb    = nullptr; // [hc, hc, n_tokens] (null for iHC)
};

// Mean over hyper-connection streams [n_embd, hc, nt] -> [n_embd, nt].
ggml_tensor * build_hc_mean(ggml_context * ctx, ggml_tensor * x);

// Stream reduction: sum_i x[:, i, :] * weights[i, :] -> [n_embd, nt].
ggml_tensor * build_hc_reduce(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  weights);

// Independent hyper-connection (iHC): no Sinkhorn, no cross-stream comb matrix.
// Grounded in hy-v4-flash.cpp:542-635.
HcPreOut build_ihc_pre(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  hc_fn,
    ggml_tensor *  hc_scale,
    ggml_tensor *  hc_base,
    float          hc_eps,
    float          hc_magnitude,
    float          norm_eps);

ggml_tensor * build_ihc_post(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  residual,
    ggml_tensor *  post);

// Manifold hyper-connection (mHC) with Sinkhorn doubly-stochastic stream mixing.
// Grounded in deepseek4.cpp:308-448 and glm5-next.cpp:399-460.
ggml_tensor * build_mhc_sinkhorn(
    ggml_context * ctx,
    ggml_tensor *  comb,
    float          hc_eps,
    int64_t        sinkhorn_iters);

HcPreOut build_mhc_pre(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  hc_fn,
    ggml_tensor *  hc_scale,
    ggml_tensor *  hc_base,
    float          hc_eps,
    int64_t        sinkhorn_iters,
    float          norm_eps);

ggml_tensor * build_mhc_post(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  residual,
    ggml_tensor *  post,
    ggml_tensor *  comb);

// Shared final HC head reduction [n_embd, hc, nt] -> [n_embd, nt].
ggml_tensor * build_hc_head(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  hc_fn,
    ggml_tensor *  hc_scale,
    ggml_tensor *  hc_base,
    float          hc_eps,
    float          norm_eps);

} // namespace zwaan::native::hc
