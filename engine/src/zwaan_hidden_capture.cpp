// Zwaan Native Opt-In Hidden-State Capture Helpers (extracted from zwaan_qwen2_graph.cpp).
// Supports ResultNorm (-1), un-collapsed qwen4exp HyperConnResidual (-2),
// PreNormFinal (-3), and per-layer l_out-<il> (>= 0). Zero overhead when disabled.
//
// HyperConn (qwen4exp, hc_count > 1):
//   - HiddenTapId::HyperConnResidual (-2) preserves the un-collapsed [n_embd * hc_count, n_tokens]
//     residual tensor ("result_hc_res") expected by NativeMtpDrafter.
//   - Per-layer l_out-<il> (>= 0) collapses [n_embd, hc_count, n_tokens] to [n_embd, n_tokens]
//     via upstream llama.cpp (1579b02) qwen4exp.cpp:351-362 hc_stream_mean:
//         mean(x)[d, t] = (1 / hc_count) * sum_{s=0}^{hc_count - 1} x[d, s, t]
//     so row width matches llama-context.cpp:3663 (row_floats == n_embd).
//     Note: upstream res->t_layer_inp[il] taps the input to layer il (== l_out-(il-1));
//     community checkpoints setting dflash.target_feature="hc_mixed" instead expect the
//     post-mixer attn_mix.mixed tensor ("hc_mixed-<il>") produced inside build_hc_mix().

#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace zwaan::native {

namespace {

ggml_tensor * collapse_hc_stream_mean(ggml_context * ctx, ggml_tensor * x, int32_t cap_id) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];
    ggml_tensor * acc = ggml_cont(ctx, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0));
    for (int64_t s = 1; s < hc; ++s) {
        ggml_tensor * slice = ggml_cont(
            ctx, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], static_cast<size_t>(s) * x->nb[1]));
        acc = ggml_add(ctx, acc, slice);
    }
    ggml_tensor * mean = ggml_scale(ctx, acc, 1.0f / static_cast<float>(hc));
    char name[48];
    std::snprintf(name, sizeof(name), "l_out_hc_mean-%d", cap_id);
    ggml_set_name(mean, name);
    return mean;
}

} // namespace

void Qwen2Runner::tag_hidden_capture_nodes(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  inp_layer0,
        ggml_tensor *  inpL,
        ggml_tensor *  res_hc,
        int64_t        n_embd,
        int64_t        hc_count,
        GraphHandles & out_h) {
    out_h.hidden_nodes.clear();
    if (!hidden_capture_enabled_ || hidden_capture_layers_.empty()) {
        return;
    }

    auto want = [&](int32_t id) -> bool {
        return std::find(hidden_capture_layers_.begin(), hidden_capture_layers_.end(), id) !=
               hidden_capture_layers_.end();
    };

    if (want(static_cast<int32_t>(HiddenTapId::InputEmbd)) && inp_layer0) {
        ggml_set_output(inp_layer0);
        ggml_build_forward_expand(gf, inp_layer0);
        out_h.hidden_nodes.push_back({static_cast<int32_t>(HiddenTapId::InputEmbd), inp_layer0});
    }

    if (want(static_cast<int32_t>(HiddenTapId::HyperConnResidual)) && res_hc && hc_count > 0 && n_embd > 0) {
        ggml_tensor * hc_flat = ggml_reshape_2d(ctx, res_hc, n_embd * hc_count, res_hc->ne[2]);
        ggml_set_name(hc_flat, "result_hc_res");
        ggml_set_output(hc_flat);
        ggml_build_forward_expand(gf, hc_flat);
        out_h.hidden_nodes.push_back({static_cast<int32_t>(HiddenTapId::HyperConnResidual), hc_flat});
    }

    if (want(static_cast<int32_t>(HiddenTapId::PreNormFinal))) {
        if (inpL && res_hc == nullptr) {
            ggml_set_output(inpL);
            ggml_build_forward_expand(gf, inpL);
            out_h.hidden_nodes.push_back({static_cast<int32_t>(HiddenTapId::PreNormFinal), inpL});
        } else if (res_hc && hc_count > 1 && n_embd > 0) {
            ggml_tensor * mean = collapse_hc_stream_mean(ctx, res_hc, static_cast<int32_t>(HiddenTapId::PreNormFinal));
            ggml_set_output(mean);
            ggml_build_forward_expand(gf, mean);
            out_h.hidden_nodes.push_back({static_cast<int32_t>(HiddenTapId::PreNormFinal), mean});
        }
    }

    const int n_nodes = ggml_graph_n_nodes(gf);
    for (int ni = 0; ni < n_nodes; ++ni) {
        ggml_tensor * node = ggml_graph_node(gf, ni);
        if (!node) { continue; }
        int32_t cap_id = -999;
        if (std::strcmp(node->name, "result_norm") == 0) {
            cap_id = static_cast<int32_t>(HiddenTapId::ResultNorm);
        } else if (std::strncmp(node->name, "l_out-", 6) == 0) {
            cap_id = std::atoi(node->name + 6);
        } else {
            continue;
        }
        if (!want(cap_id)) { continue; }
        if (cap_id >= 0 && res_hc != nullptr && hc_count > 1 &&
            node->ne[0] == n_embd && node->ne[1] == hc_count && node->ne[3] == 1) {
            ggml_tensor * mean = collapse_hc_stream_mean(ctx, node, cap_id);
            ggml_set_output(mean);
            ggml_build_forward_expand(gf, mean);
            out_h.hidden_nodes.push_back({cap_id, mean});
            continue;
        }
        ggml_set_output(node);
        out_h.hidden_nodes.push_back({cap_id, node});
    }
}

} // namespace zwaan::native
