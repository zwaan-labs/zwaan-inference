// Thin C++ adapter over canonical Rust `zwaan-engine-core::spec_policy::dflash2` (R4c).
// Zero libllama / libgomp / libpython dependencies.

#include "zwaan_internal_spec_abi.h"
#include "zwaan_spec_framework.h"

#include <memory>
#include <string>
#include <vector>

namespace zwaan::native::spec {

namespace {

struct DFlash2InspectDeleter {
    void operator()(zwaan_internal_dflash2_inspect_t * p) const noexcept {
        if (p) { zwaan_internal_spec_dflash2_inspect_free(p); }
    }
};

} // namespace

std::vector<int32_t> dflash2_dp_path_walk(
        int32_t       block_size,
        int32_t       top_k,
        const float * cand_ids_f32,
        const float * pair_scores) {
    if (block_size <= 1 || top_k <= 0 || !cand_ids_f32 || !pair_scores) {
        return {};
    }
    std::vector<int32_t> path(static_cast<size_t>(block_size - 1), 0);
    const size_t n = zwaan_internal_spec_dflash2_dp_path_walk(
        block_size, top_k, cand_ids_f32, pair_scores, path.data(), path.size());
    path.resize(n);
    return path;
}

SpecStatus inspect_dflash2_header(
        const NativeGgufModel & g,
        DFlash2Info &           out_info,
        std::string &           err_out) {
    out_info = {};
    const auto & tensors = g.tensors();
    std::vector<zwaan_internal_dflash2_tensor_ref_t> refs;
    refs.reserve(tensors.size());
    for (const auto & tm : tensors) {
        zwaan_internal_dflash2_tensor_ref_t r{};
        r.name     = reinterpret_cast<const uint8_t *>(tm.name.data());
        r.name_len = tm.name.size();
        for (int d = 0; d < 4; ++d) { r.ne[d] = tm.ne[d]; }
        r.nbytes = tm.nbytes;
        refs.push_back(r);
    }

    zwaan_internal_dflash2_info_t ci{};
    zwaan_internal_dflash2_inspect_t * raw_h = nullptr;
    char err_buf[512]{};
    const int32_t st = zwaan_internal_spec_inspect_dflash2_header(
        g.kv_store_raw(), refs.data(), refs.size(), &ci, &raw_h, err_buf, sizeof(err_buf));
    std::unique_ptr<zwaan_internal_dflash2_inspect_t, DFlash2InspectDeleter> handle(raw_h);
    if (st != static_cast<int32_t>(SpecStatus::Ok) || !handle) {
        err_out = err_buf[0] ? err_buf : "failed inspecting DFlash2 header";
        return static_cast<SpecStatus>(st);
    }

    out_info.n_embd           = ci.n_embd;
    out_info.n_vocab          = ci.n_vocab;
    out_info.n_draft_vocab    = ci.n_draft_vocab;
    out_info.n_layers         = ci.n_layers;
    out_info.n_head           = ci.n_head;
    out_info.n_head_kv        = ci.n_head_kv;
    out_info.head_dim         = ci.head_dim;
    out_info.n_ff             = ci.n_ff;
    out_info.block_size       = ci.block_size;
    out_info.conv_kernel_size = ci.conv_kernel_size;
    out_info.conv_group_size  = ci.conv_group_size;
    out_info.selector_rank    = ci.selector_rank;
    out_info.selector_top_k   = ci.selector_top_k;
    out_info.mask_token_id    = ci.mask_token_id;
    out_info.causal           = ci.causal != 0u;
    out_info.softcap_post     = ci.softcap_post != 0u;
    out_info.has_own_tok_embd = ci.has_own_tok_embd != 0u;
    out_info.has_own_output   = ci.has_own_output != 0u;
    out_info.has_d2t          = ci.has_d2t != 0u;
    out_info.sliding_window   = ci.sliding_window;
    for (int i = 0; i < 4; ++i) { out_info.rope_sections[i] = ci.rope_sections[i]; }
    out_info.rms_eps          = ci.rms_eps;
    out_info.rope_freq_base   = ci.rope_freq_base;
    out_info.embd_scale       = ci.embd_scale;
    out_info.attn_scale       = ci.attn_scale;
    out_info.logit_scale      = ci.logit_scale;
    out_info.logit_softcap    = ci.logit_softcap;
    out_info.hidden_act       = ci.hidden_act;
    out_info.weight_bytes     = ci.weight_bytes;
    out_info.kv_bytes         = ci.kv_bytes;
    out_info.scratch_bytes    = ci.scratch_bytes;

    const int32_t * tl_ptr = nullptr;
    size_t tl_len = 0;
    const uint8_t * swa_ptr = nullptr;
    size_t swa_len = 0;
    zwaan_internal_spec_dflash2_inspect_vectors(handle.get(), &tl_ptr, &tl_len, &swa_ptr, &swa_len);
    if (tl_ptr && tl_len > 0) {
        out_info.target_layers.assign(tl_ptr, tl_ptr + tl_len);
    }
    if (swa_ptr && swa_len > 0) {
        out_info.is_swa_layer.assign(swa_ptr, swa_ptr + swa_len);
    }
    return SpecStatus::Ok;
}

} // namespace zwaan::native::spec
