// Zwaan Native DFlash2 Header Inspection & Viterbi DP Path Walk (extracted from zwaan_spec_dflash2.cpp).
// Pure libggml implementation (zero libllama / libgomp / libpython dependencies).

#include "zwaan_spec_framework.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native::spec {

namespace {

inline std::string df_key(const char * suf) { return std::string("dflash.") + suf; }

bool df_u32(const NativeGgufModel & g, const std::string & k, uint32_t & out) {
    if (auto u = g.kv_u64(k)) {
        if (*u <= std::numeric_limits<uint32_t>::max()) { out = static_cast<uint32_t>(*u); return true; }
        return false;
    }
    if (auto v = g.kv_i64(k)) {
        if (*v >= 0 && *v <= std::numeric_limits<uint32_t>::max()) { out = static_cast<uint32_t>(*v); return true; }
    }
    return false;
}

bool df_f32(const NativeGgufModel & g, const std::string & k, float & out) {
    if (auto v = g.kv_f64(k)) { out = static_cast<float>(*v); return true; }
    return false;
}

} // namespace

std::vector<int32_t> dflash2_dp_path_walk(
        int32_t       block_size,
        int32_t       top_k,
        const float * cand_ids_f32,
        const float * pair_scores) {
    if (block_size <= 1 || top_k <= 0 || !cand_ids_f32 || !pair_scores) {
        return {};
    }
    const size_t tk = static_cast<size_t>(top_k);
    const size_t kk = tk * tk;
    std::vector<double> dp_prev(tk, 0.0), dp_cur(tk, 0.0);
    std::vector<int32_t> back(static_cast<size_t>(block_size) * tk, 0);

    // Position 1: predecessor is anchor (identical rows per dflash2.cpp:175-177).
    for (size_t j = 0; j < tk; ++j) {
        dp_prev[j] = static_cast<double>(pair_scores[kk + j]);
    }
    for (int32_t p = 2; p < block_size; ++p) {
        const float * mat = pair_scores + static_cast<size_t>(p) * kk;
        for (size_t j = 0; j < tk; ++j) {
            double best_s = -std::numeric_limits<double>::infinity();
            int32_t best_i = 0;
            for (size_t i = 0; i < tk; ++i) {
                const double s = dp_prev[i] + static_cast<double>(mat[i * tk + j]);
                if (s > best_s) { best_s = s; best_i = static_cast<int32_t>(i); }
            }
            dp_cur[j] = best_s;
            back[static_cast<size_t>(p) * tk + j] = best_i;
        }
        dp_prev.swap(dp_cur);
    }

    int32_t best_last = 0;
    for (size_t j = 1; j < tk; ++j) {
        if (dp_prev[j] > dp_prev[static_cast<size_t>(best_last)]) {
            best_last = static_cast<int32_t>(j);
        }
    }
    std::vector<int32_t> path(static_cast<size_t>(block_size - 1), 0);
    int32_t cur = best_last;
    for (int32_t p = block_size - 1; p >= 1; --p) {
        const float cid = cand_ids_f32[static_cast<size_t>(p) * tk + static_cast<size_t>(cur)];
        path[static_cast<size_t>(p - 1)] = static_cast<int32_t>(std::llround(cid));
        if (p > 1) {
            cur = back[static_cast<size_t>(p) * tk + static_cast<size_t>(cur)];
        }
    }
    return path;
}

SpecStatus inspect_dflash2_header(
        const NativeGgufModel & g,
        DFlash2Info &           out_info,
        std::string &           err_out) {
    out_info = {};
    const auto arch_opt = g.kv_string("general.architecture");
    if (!arch_opt || *arch_opt != "dflash") {
        err_out = "not a dflash architecture GGUF";
        return SpecStatus::Unsupported;
    }
    if (!g.find_tensor("selector_hidden.weight")) {
        err_out = "dflash GGUF lacks selector_hidden.weight (not DFlash2)";
        return SpecStatus::Unsupported;
    }
    if (g.find_tensor("blk.0.ctx_mix.weight") &&
        (!g.find_tensor("fc.weight") || !g.find_tensor("enc.output_norm.weight"))) {
        err_out = "dflash2_ctx_mix_unsupported: per-layer ctx_mix draft lacks shared fc/enc.output_norm";
        return SpecStatus::Unsupported;
    }
    uint32_t n_embd = 0, n_layer = 0, n_head = 0, n_head_kv = 0, n_ff = 0, head_dim = 0;
    uint32_t bsz = 0, cks = 0, cgs = 0, rank = 0, top_k = 0;
    if (!df_u32(g, df_key("embedding_length"), n_embd) || n_embd == 0 ||
        !df_u32(g, df_key("block_count"), n_layer) || n_layer == 0 ||
        !df_u32(g, df_key("attention.head_count"), n_head) || n_head == 0 ||
        !df_u32(g, df_key("block_size"), bsz) || bsz < 2 ||
        !df_u32(g, df_key("conv_kernel_size"), cks) || cks == 0 ||
        !df_u32(g, df_key("conv_group_size"), cgs) || cgs == 0 ||
        !df_u32(g, df_key("selector_rank"), rank) || rank == 0 ||
        !df_u32(g, df_key("selector_top_k"), top_k) || top_k == 0) {
        err_out = "DFlash2 GGUF missing required geometry/conv/selector metadata";
        return SpecStatus::InvalidArgument;
    }
    if ((n_embd % cgs) != 0) {
        err_out = "DFlash2 embedding_length must be divisible by conv_group_size";
        return SpecStatus::InvalidArgument;
    }
    if (static_cast<uint64_t>(n_embd) < static_cast<uint64_t>(top_k) * (static_cast<uint64_t>(top_k) + 1u)) {
        err_out = "DFlash2 embedding_length too small for selector lattice top_k*(top_k+1)";
        return SpecStatus::InvalidArgument;
    }
    if (!df_u32(g, df_key("attention.head_count_kv"), n_head_kv) || n_head_kv == 0) { n_head_kv = n_head; }
    if (!df_u32(g, df_key("attention.key_length"), head_dim) || head_dim == 0) { head_dim = n_embd / n_head; }
    if (head_dim == 0 || (head_dim % 2) != 0 || (n_head % n_head_kv) != 0) {
        err_out = "DFlash2 invalid attention head geometry";
        return SpecStatus::InvalidArgument;
    }
    if (!df_u32(g, df_key("feed_forward_length"), n_ff) || n_ff == 0) { n_ff = n_embd * 4u; }

    auto req_t = [&](const std::string & name) -> bool {
        if (!g.find_tensor(name)) {
            err_out = "missing DFlash2 tensor: " + name;
            return false;
        }
        return true;
    };
    static const char * kGlobalReq[] = {
        "fc.weight", "enc.output_norm.weight", "output_norm.weight",
        "selector_predecessor.weight", "selector_successor.weight", "selector_hidden.weight",
    };
    for (const char * nm : kGlobalReq) {
        if (!req_t(nm)) { return SpecStatus::InvalidArgument; }
    }
    static const char * kLayerReq[] = {
        "attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
        "attn_q.weight", "attn_k.weight", "attn_output.weight",
        "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_conv_base", "attn_conv_proj.weight", "ffn_conv_base", "ffn_conv_proj.weight",
    };
    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char * suf : kLayerReq) {
            if (!req_t(p + suf)) { return SpecStatus::InvalidArgument; }
        }
    }

    const auto tl = g.kv_i64_array(df_key("target_layers"));
    if (!tl || tl->empty()) {
        err_out = "DFlash2 requires non-empty dflash.target_layers";
        return SpecStatus::InvalidArgument;
    }
    for (int64_t id : *tl) {
        if (id < 0) { err_out = "DFlash2 target_layers entry must be non-negative"; return SpecStatus::InvalidArgument; }
        out_info.target_layers.push_back(static_cast<int32_t>(id));
    }

    uint32_t mask_tok = 0;
    if (!df_u32(g, "tokenizer.ggml.mask_token_id", mask_tok) ||
        mask_tok > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        err_out = "DFlash2 requires non-negative INT32 tokenizer.ggml.mask_token_id";
        return SpecStatus::InvalidArgument;
    }
    out_info.mask_token_id = static_cast<int32_t>(mask_tok);
    if (auto cb = g.kv_bool(df_key("attention.causal"))) { out_info.causal = *cb; }
    uint32_t swa = 0;
    df_u32(g, df_key("attention.sliding_window"), swa);
    out_info.sliding_window = static_cast<int32_t>(swa);
    const auto swa_pat = g.kv_i64_array(df_key("attention.sliding_window_pattern"));
    if (swa_pat && swa_pat->size() == n_layer) {
        out_info.is_swa_layer.resize(n_layer, 0u);
        for (size_t i = 0; i < n_layer; ++i) {
            out_info.is_swa_layer[i] = ((*swa_pat)[i] != 0) ? 1u : 0u;
        }
    } else if (swa > 0) {
        out_info.is_swa_layer.assign(n_layer, 1u);
    } else {
        out_info.is_swa_layer.assign(n_layer, 0u);
    }
    auto rsecs = g.kv_i64_array(df_key("rope.dimension_sections"));
    if (!rsecs) { rsecs = g.kv_i64_array(df_key("rope.sections")); }
    if (rsecs && rsecs->size() >= 4u) {
        for (size_t i = 0; i < 4u; ++i) {
            out_info.rope_sections[i] = static_cast<int32_t>((*rsecs)[i]);
        }
    }

    out_info.n_embd           = static_cast<int32_t>(n_embd);
    out_info.n_layers         = static_cast<int32_t>(n_layer);
    out_info.n_head           = static_cast<int32_t>(n_head);
    out_info.n_head_kv        = static_cast<int32_t>(n_head_kv);
    out_info.head_dim         = static_cast<int32_t>(head_dim);
    out_info.n_ff             = static_cast<int32_t>(n_ff);
    out_info.block_size       = static_cast<int32_t>(bsz);
    out_info.conv_kernel_size = static_cast<int32_t>(cks);
    out_info.conv_group_size  = static_cast<int32_t>(cgs);
    out_info.selector_rank    = static_cast<int32_t>(rank);
    out_info.selector_top_k   = static_cast<int32_t>(top_k);
    df_f32(g, df_key("attention.layer_norm_rms_epsilon"), out_info.rms_eps);
    df_f32(g, df_key("rope.freq_base"), out_info.rope_freq_base);
    df_f32(g, df_key("embedding_scale"), out_info.embd_scale);
    df_f32(g, df_key("attention.scale"), out_info.attn_scale);
    df_f32(g, df_key("logit_scale"), out_info.logit_scale);
    df_f32(g, df_key("final_logit_softcapping"), out_info.logit_softcap);
    if (auto sp = g.kv_bool(df_key("selector_softcap_after_correction"))) { out_info.softcap_post = *sp; }
    if (auto act = g.kv_string(df_key("hidden_act"))) {
        if (*act == "gelu" || *act == "gelu_pytorch_tanh") { out_info.hidden_act = 1; }
        else if (*act != "silu") { err_out = "unsupported DFlash2 hidden_act: " + *act; return SpecStatus::Unsupported; }
    }
    uint32_t nv = 0;
    df_u32(g, df_key("vocab_size"), nv);
    out_info.n_vocab = static_cast<int32_t>(nv);
    if (const auto * d2t_t = g.find_tensor("d2t")) {
        out_info.has_d2t = true;
        out_info.n_draft_vocab = static_cast<int32_t>(d2t_t->ne[0]);
    } else if (const auto * out_t = g.find_tensor("output.weight")) {
        out_info.n_draft_vocab = static_cast<int32_t>(out_t->ne[1]);
        if (out_info.n_vocab == 0) { out_info.n_vocab = out_info.n_draft_vocab; }
    } else if (const auto * emb_t = g.find_tensor("token_embd.weight")) {
        out_info.n_draft_vocab = static_cast<int32_t>(emb_t->ne[1]);
        if (out_info.n_vocab == 0) { out_info.n_vocab = out_info.n_draft_vocab; }
    }
    if (out_info.n_vocab > 0 && out_info.mask_token_id >= out_info.n_vocab) {
        err_out = "DFlash2 tokenizer.ggml.mask_token_id out of vocab bounds";
        return SpecStatus::InvalidArgument;
    }
    out_info.has_own_tok_embd = (g.find_tensor("token_embd.weight") != nullptr);
    out_info.has_own_output   = (g.find_tensor("output.weight") != nullptr);

    uint64_t wbytes = 0;
    for (const auto & tm : g.tensors()) {
        if (wbytes > std::numeric_limits<uint64_t>::max() - tm.nbytes) {
            err_out = "DFlash2 weight byte calculation overflow";
            return SpecStatus::AdmissionRejected;
        }
        wbytes += tm.nbytes;
    }
    out_info.weight_bytes = wbytes;
    out_info.scratch_bytes = static_cast<uint64_t>(bsz) * static_cast<uint64_t>(n_embd) * 32u * sizeof(float);
    return SpecStatus::Ok;
}

} // namespace zwaan::native::spec
