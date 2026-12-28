// Zwaan Native Opt-In Hidden-State Capture Helpers (extracted from zwaan_qwen2_graph.cpp).
// Supports ResultNorm (-1), un-collapsed qwen4exp HyperConnResidual (-2),
// PreNormFinal (-3), and per-layer l_out-<il> (>= 0). Zero overhead when disabled.

#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace zwaan::native {

void Qwen2Runner::tag_hidden_capture_nodes(
        ggml_context * ctx,
        ggml_cgraph *  gf,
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

    if (want(static_cast<int32_t>(HiddenTapId::HyperConnResidual)) && res_hc && hc_count > 0 && n_embd > 0) {
        ggml_tensor * hc_flat = ggml_reshape_2d(ctx, res_hc, n_embd * hc_count, res_hc->ne[2]);
        ggml_set_name(hc_flat, "result_hc_res");
        ggml_set_output(hc_flat);
        ggml_build_forward_expand(gf, hc_flat);
        out_h.hidden_nodes.push_back({static_cast<int32_t>(HiddenTapId::HyperConnResidual), hc_flat});
    }

    if (want(static_cast<int32_t>(HiddenTapId::PreNormFinal)) && inpL && res_hc == nullptr) {
        ggml_set_output(inpL);
        ggml_build_forward_expand(gf, inpL);
        out_h.hidden_nodes.push_back({static_cast<int32_t>(HiddenTapId::PreNormFinal), inpL});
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
        ggml_set_output(node);
        out_h.hidden_nodes.push_back({cap_id, node});
    }
}

} // namespace zwaan::native
