// Zwaan Native DFlash2 Block-Diffusion Speculative Drafter (Track C2).
// Pure libggml implementation (zero libllama / libgomp / libpython dependencies).
// Reference spec: upstream llama.cpp 1579b02 src/models/dflash.cpp & src/models/dflash2.cpp.
// Implements: metadata/tensor fail-closed validation, feature KV injection,
// block-local two-tap dynamic depthwise convolutions, non-causal block attention,
// pairwise bilinear path selector lattice, and exact CPU Viterbi DP path walk.

#include "zwaan_spec_framework.h"
#include "zwaan_backend_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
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

inline uint64_t df_elapsed_us(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

// Exact block-local dynamic depthwise conv (dflash2.cpp:53-116).
// Left-pads strictly inside block_size so taps never cross block boundaries.
ggml_tensor * build_dflash2_conv_op(
        ggml_context * ctx,
        ggml_tensor *  hidden,
        ggml_tensor *  dynamic,
        ggml_tensor *  base,
        int            side,
        int64_t        block_size,
        int64_t        kernel_size,
        int64_t        group_size) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_groups    = hidden_size / group_size;
    const int64_t n_blocks    = n_tokens / block_size;
    if (!ggml_is_contiguous(hidden))  { hidden  = ggml_cont_2d(ctx, hidden, hidden_size, n_tokens); }
    if (!ggml_is_contiguous(dynamic)) { dynamic = ggml_cont_2d(ctx, dynamic, dynamic->ne[0], n_tokens); }

    ggml_tensor * blocks = ggml_reshape_3d(ctx, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx, coeffs, n_groups, kernel_size, n_tokens,
        coeffs->nb[1], coeffs->nb[3], static_cast<size_t>(side) * coeffs->nb[2]);
    ggml_tensor * coeff_all = ggml_repeat_4d(ctx,
        ggml_reshape_4d(ctx, ggml_cont(ctx, coeffs_side), 1, n_groups, kernel_size, n_tokens),
        group_size, n_groups, kernel_size, n_tokens);
    ggml_tensor * base_side = ggml_reshape_4d(ctx,
        ggml_view_1d(ctx, base, hidden_size * kernel_size, static_cast<size_t>(side) * base->nb[2]),
        group_size, n_groups, kernel_size, 1);
    ggml_tensor * weight_all = ggml_add(ctx, coeff_all, base_side);

    const int64_t n_taps = std::min(kernel_size, block_size);
    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx, blocks, hidden_size, block_size - tap, n_blocks,
                blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx, previous, 0, 0, static_cast<int>(tap), 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx, values, hidden_size, n_tokens);
        ggml_tensor * weight = ggml_reshape_2d(ctx,
            ggml_cont(ctx, ggml_view_4d(ctx, weight_all, group_size, n_groups, 1, n_tokens,
                weight_all->nb[1], weight_all->nb[2], weight_all->nb[3],
                static_cast<size_t>(tap) * weight_all->nb[2])),
            hidden_size, n_tokens);
        ggml_tensor * term = ggml_mul(ctx, weight, values);
        result = result ? ggml_add(ctx, result, term) : term;
    }
    return result;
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
        (!g.find_tensor("fc.weight") || !g.find_tensor("enc_output_norm.weight"))) {
        err_out = "dflash2_ctx_mix_unsupported: per-layer ctx_mix draft lacks shared fc/enc_output_norm";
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
        "fc.weight", "enc_output_norm.weight", "output_norm.weight",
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

namespace {

class DFlash2Drafter final : public ISpecDrafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter() override { free_all(); }

    SpecStatus load(
            const std::string &   gguf_path,
            const DFlash2Config & cfg,
            const ggml_tensor *   target_tok_embd,
            const ggml_tensor *   target_output,
            std::string &         err_out) {
        ensure_ggml_backends_loaded();
        cfg_ = cfg;
        cfg_.n_ctx     = cfg.n_ctx > 0 ? cfg.n_ctx : 512;
        cfg_.n_seq_max = cfg.n_seq_max > 0 ? cfg.n_seq_max : 1;
        cfg_.n_threads = cfg.n_threads > 0 ? cfg.n_threads : 2;
        ext_tok_embd_  = target_tok_embd;
        ext_output_    = target_output;

        LoaderOptions lopt{};
        lopt.map_tensors = true;
        auto lerr = NativeGgufModel::open(gguf_path, lopt, gguf_);
        if (!lerr.ok() || !gguf_) {
            err_out = "failed to open DFlash2 GGUF: " + lerr.message;
            return SpecStatus::InvalidArgument;
        }
        SpecStatus st = inspect_dflash2_header(*gguf_, info_, err_out);
        if (st != SpecStatus::Ok) { return st; }

        const uint64_t kv_per_seq = static_cast<uint64_t>(info_.n_layers) * 2u *
            static_cast<uint64_t>(cfg_.n_ctx) * static_cast<uint64_t>(info_.n_head_kv) *
            static_cast<uint64_t>(info_.head_dim) * sizeof(float);
        if (kv_per_seq > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(cfg_.n_seq_max)) {
            err_out = "DFlash2 KV size overflow";
            return SpecStatus::AdmissionRejected;
        }
        info_.kv_bytes = kv_per_seq * static_cast<uint64_t>(cfg_.n_seq_max);
        if (info_.n_vocab <= 0 && ext_output_) { info_.n_vocab = static_cast<int32_t>(ext_output_->ne[1]); }
        if (info_.n_draft_vocab <= 0) { info_.n_draft_vocab = info_.n_vocab; }

        caps_.method                    = SpecMethodId::DFlash2;
        caps_.tap_kind                  = SpecTapKind::LayerOut;
        caps_.device_affinity           = SpecDeviceAffinity::Cpu;
        caps_.requires_hidden_capture   = true;
        caps_.supports_recurrent_target = true;
        caps_.requires_own_kv           = true;
        caps_.has_d2t                   = info_.has_d2t;
        caps_.has_pairwise_selector     = true;
        caps_.parallel_block_size       = info_.block_size;
        caps_.tap_layer_ids             = info_.target_layers;
        caps_.estimated_weight_bytes    = info_.weight_bytes;
        caps_.estimated_kv_bytes        = info_.kv_bytes;
        caps_.estimated_scratch_bytes   = info_.scratch_bytes;
        caps_.admitted                  = true;

        const auto adm = check_draft_budget_admission(
            caps_, cfg_.max_draft_vram_bytes, cfg_.max_draft_ram_bytes,
            zwaan_probe_host_memory(), 0, 0);
        if (!adm.admitted) {
            caps_.admitted = false;
            caps_.reject_reason = adm.reason;
            err_out = adm.reason;
            return SpecStatus::AdmissionRejected;
        }

        cpu_dev_ = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        cpu_be_  = cpu_dev_ ? ggml_backend_dev_init(cpu_dev_, nullptr) : nullptr;
        if (!cpu_be_) { err_out = "failed to init CPU backend for DFlash2"; return SpecStatus::InternalError; }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu_dev_);
        auto set_nt = reg ? reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads")) : nullptr;
        if (set_nt) { set_nt(cpu_be_, cfg_.n_threads); }
        detail::select_draft_backend(
            info_.weight_bytes, info_.kv_bytes, info_.scratch_bytes,
            cfg_.max_draft_vram_bytes, cfg_.n_threads, cpu_dev_, cpu_be_,
            exec_dev_, exec_be_, use_gpu_, owns_exec_be_);
        caps_.device_affinity = use_gpu_ ? SpecDeviceAffinity::Gpu : SpecDeviceAffinity::Cpu;

        wctx_ = ggml_init({ggml_tensor_overhead() * (gguf_->tensors().size() + 8u) + 4096u, nullptr, true});
        if (!wctx_) { err_out = "ggml_init failed for DFlash2 weights"; return SpecStatus::OutOfMemory; }

        auto need = [&](const char * name, bool req, ggml_tensor * & out) -> bool {
            out = nullptr;
            const TensorDesc * td = gguf_->find_tensor(name);
            if (!td) {
                if (req) { err_out = std::string("missing DFlash2 tensor: ") + name; return false; }
                return true;
            }
            ggml_tensor * t = ggml_new_tensor(wctx_, static_cast<ggml_type>(td->quant.type_id),
                                              static_cast<int>(td->n_dims), td->ne.data());
            if (!t) { err_out = std::string("ggml_new_tensor failed for ") + name; return false; }
            ggml_set_name(t, name);
            out = t;
            return true;
        };

        if (!need("fc.weight", true, fc_) ||
            !need("enc_output_norm.weight", true, enc_norm_) ||
            !need("output_norm.weight", true, out_norm_) ||
            !need("selector_predecessor.weight", true, sel_prev_) ||
            !need("selector_successor.weight", true, sel_next_) ||
            !need("selector_hidden.weight", true, sel_hid_) ||
            !need("token_embd.weight", false, tok_embd_) ||
            !need("token_embd_norm.weight", false, tok_norm_) ||
            !need("output.weight", false, output_) ||
            !need("d2t", false, d2t_)) {
            return SpecStatus::InvalidArgument;
        }
        const int64_t expected_inp = static_cast<int64_t>(info_.target_layers.size()) * info_.n_embd;
        if (fc_->ne[0] != expected_inp || fc_->ne[1] != info_.n_embd) {
            err_out = "DFlash2 fc.weight shape mismatch vs target_layers * n_embd -> n_embd";
            return SpecStatus::InvalidArgument;
        }
        if (sel_hid_->ne[0] != info_.n_embd || sel_hid_->ne[1] != info_.selector_rank ||
            sel_prev_->ne[0] != info_.selector_rank || sel_next_->ne[0] != info_.selector_rank) {
            err_out = "DFlash2 selector tensor shape mismatch";
            return SpecStatus::InvalidArgument;
        }
        const int64_t n_groups = info_.n_embd / info_.conv_group_size;
        const int64_t proj_dim = 2 * info_.conv_kernel_size * n_groups;
        layers_.resize(static_cast<size_t>(info_.n_layers));
        char nb[96];
        for (int32_t il = 0; il < info_.n_layers; ++il) {
            auto & lw = layers_[static_cast<size_t>(il)];
            auto tn = [&](const char * s) -> const char * { std::snprintf(nb, sizeof(nb), "blk.%d.%s", il, s); return nb; };
            if (!need(tn("attn_norm.weight"), true, lw.attn_norm) ||
                !need(tn("attn_q_norm.weight"), true, lw.q_norm) ||
                !need(tn("attn_k_norm.weight"), true, lw.k_norm) ||
                !need(tn("attn_q.weight"), true, lw.wq) ||
                !need(tn("attn_k.weight"), true, lw.wk) ||
                !need(tn("attn_v.weight"), false, lw.wv) ||
                !need(tn("attn_output.weight"), true, lw.wo) ||
                !need(tn("attn_post_norm.weight"), false, lw.attn_post_norm) ||
                !need(tn("ffn_norm.weight"), true, lw.ffn_norm) ||
                !need(tn("ffn_gate.weight"), true, lw.ffn_gate) ||
                !need(tn("ffn_up.weight"), true, lw.ffn_up) ||
                !need(tn("ffn_down.weight"), true, lw.ffn_down) ||
                !need(tn("ffn_post_norm.weight"), false, lw.ffn_post_norm) ||
                !need(tn("layer_output_scale.weight"), false, lw.out_scale) ||
                !need(tn("attn_conv_base"), true, lw.attn_conv_base) ||
                !need(tn("attn_conv_proj.weight"), true, lw.attn_conv_proj) ||
                !need(tn("ffn_conv_base"), true, lw.ffn_conv_base) ||
                !need(tn("ffn_conv_proj.weight"), true, lw.ffn_conv_proj)) {
                return SpecStatus::InvalidArgument;
            }
            if (lw.attn_conv_proj->ne[0] != info_.n_embd || lw.attn_conv_proj->ne[1] != proj_dim ||
                lw.ffn_conv_proj->ne[0] != info_.n_embd || lw.ffn_conv_proj->ne[1] != proj_dim) {
                err_out = "DFlash2 conv_proj shape mismatch at layer " + std::to_string(il);
                return SpecStatus::InvalidArgument;
            }
        }

        wbuf_ = ggml_backend_alloc_ctx_tensors(wctx_, exec_be_);
        if (!wbuf_) { err_out = "failed to alloc DFlash2 weight buffer"; return SpecStatus::OutOfMemory; }
        if (!output_ && ext_output_ &&
            !detail::tensor_matches_backend(ext_output_, exec_be_) &&
            !detail::tensor_on_host(ext_output_) && ext_output_->buffer) {
            ggml_backend_dev_t odev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(ext_output_->buffer));
            if (odev) { ext_out_be_ = ggml_backend_dev_init(odev, nullptr); }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(wctx_); t; t = ggml_get_next_tensor(wctx_, t)) {
            const TensorDesc * td = gguf_->find_tensor(t->name);
            if (!td) { continue; }
            std::vector<uint8_t> raw(ggml_nbytes(t));
            auto rerr = gguf_->read_tensor_bytes(*td, raw.data(), raw.size());
            if (!rerr.ok()) { err_out = "failed reading DFlash2 tensor " + td->name; return SpecStatus::InvalidArgument; }
            ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
        }
        if (d2t_) {
            if (d2t_->type != GGML_TYPE_I64 || d2t_->ne[0] != info_.n_draft_vocab) {
                err_out = "DFlash2 d2t must be I64[n_draft_vocab]";
                return SpecStatus::InvalidArgument;
            }
            d2t_host_.resize(static_cast<size_t>(info_.n_draft_vocab));
            ggml_backend_tensor_get(d2t_, d2t_host_.data(), 0, d2t_host_.size() * sizeof(int64_t));
            for (int64_t id : d2t_host_) {
                if (id < 0 || id >= info_.n_vocab) { err_out = "DFlash2 d2t index out of range"; return SpecStatus::InvalidArgument; }
            }
        }

        seqs_.resize(static_cast<size_t>(cfg_.n_seq_max));
        const size_t kv_elems = static_cast<size_t>(cfg_.n_ctx) *
            static_cast<size_t>(info_.n_head_kv) * static_cast<size_t>(info_.head_dim);
        for (auto & s : seqs_) {
            s.k.assign(static_cast<size_t>(info_.n_layers), std::vector<float>(kv_elems, 0.0f));
            s.v.assign(static_cast<size_t>(info_.n_layers), std::vector<float>(kv_elems, 0.0f));
        }
        return SpecStatus::Ok;
    }

    const SpecCapabilities & capabilities() const override { return caps_; }

    SpecAdmissionResult admit(
            const ZwaanResourceBudget &, const ZwaanHostMemorySnapshot & host_mem,
            size_t free_vram, size_t total_vram) const override {
        return check_draft_budget_admission(caps_, cfg_.max_draft_vram_bytes, cfg_.max_draft_ram_bytes,
                                            host_mem, free_vram, total_vram);
    }

    SpecStatus on_target_commit(
            int32_t seq_id, const int32_t *, const int32_t * positions, size_t n_tokens,
            const float * target_hidden, size_t width, std::string & err_out) override {
        if (seq_id < 0 || seq_id >= cfg_.n_seq_max || !positions || !target_hidden || n_tokens == 0) {
            err_out = "invalid args to DFlash2 on_target_commit";
            return SpecStatus::InvalidArgument;
        }
        const size_t exp_w = info_.target_layers.size() * static_cast<size_t>(info_.n_embd);
        if (width != exp_w || !detail::check_finite(target_hidden, n_tokens * exp_w)) {
            err_out = "DFlash2 target_hidden shape or finiteness check failed";
            return SpecStatus::InvalidArgument;
        }
        auto & skv = seqs_[static_cast<size_t>(seq_id)];
        const int32_t ne = info_.n_embd, hd = info_.head_dim, nhkv = info_.n_head_kv;
        const int32_t kv_stride = nhkv * hd;
        for (size_t i = 0; i < n_tokens; ++i) {
            if (positions[i] < 0 || positions[i] >= cfg_.n_ctx) {
                err_out = "DFlash2 inject position out of draft n_ctx bounds";
                return SpecStatus::InvalidArgument;
            }
        }
        std::vector<float> inp_g(n_tokens * static_cast<size_t>(ne));
        {
            ggml_context * c0 = ggml_init({ggml_tensor_overhead() * 24u + 4096u, nullptr, true});
            ggml_tensor * xt = ggml_new_tensor_2d(c0, GGML_TYPE_F32, static_cast<int64_t>(exp_w), static_cast<int64_t>(n_tokens));
            ggml_tensor * g_t = detail::rms_norm_op(c0, ggml_mul_mat(c0, fc_, xt), enc_norm_, info_.rms_eps);
            std::vector<float> xv(target_hidden, target_hidden + n_tokens * exp_w);
            const bool ok = detail::compute_and_extract(exec_be_, c0, g_t, {{xt, std::move(xv)}}, {{g_t, inp_g.data()}}, err_out, &pool_);
            ggml_free(c0);
            if (!ok) { return SpecStatus::InternalError; }
        }
        for (int32_t il = 0; il < info_.n_layers; ++il) {
            const auto & lw = layers_[static_cast<size_t>(il)];
            std::vector<float> kn(n_tokens * static_cast<size_t>(kv_stride));
            std::vector<float> vn(n_tokens * static_cast<size_t>(kv_stride));
            ggml_context * cl = ggml_init({ggml_tensor_overhead() * 48u + 4096u, nullptr, true});
            ggml_tensor * xg = ggml_new_tensor_2d(cl, GGML_TYPE_F32, ne, static_cast<int64_t>(n_tokens));
            ggml_tensor * pp = ggml_new_tensor_1d(cl, GGML_TYPE_I32, static_cast<int64_t>(n_tokens));
            ggml_tensor * kc = ggml_reshape_3d(cl, ggml_mul_mat(cl, lw.wk, xg), hd, nhkv, static_cast<int64_t>(n_tokens));
            ggml_tensor * vc = lw.wv ? ggml_reshape_3d(cl, ggml_mul_mat(cl, lw.wv, xg), hd, nhkv, static_cast<int64_t>(n_tokens)) : kc;
            kc = detail::rms_norm_op(cl, kc, lw.k_norm, info_.rms_eps);
            if (!lw.wv) { vc = ggml_rms_norm(cl, vc, info_.rms_eps); }
            kc = ggml_rope_ext(cl, kc, pp, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, info_.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_backend_buffer_t b = nullptr;
            ggml_context * gctx = ggml_init({ggml_tensor_overhead() * 32u + ggml_graph_overhead() + 4096u, nullptr, true});
            b = ggml_backend_alloc_ctx_tensors(cl, exec_be_);
            bool ok = (b != nullptr && gctx != nullptr);
            if (ok) {
                ggml_backend_tensor_set(xg, inp_g.data(), 0, inp_g.size() * sizeof(float));
                ggml_backend_tensor_set(pp, positions, 0, n_tokens * sizeof(int32_t));
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, kc);
                ggml_build_forward_expand(gf, vc);
                ok = (ggml_backend_graph_compute(exec_be_, gf) == GGML_STATUS_SUCCESS);
                if (ok) {
                    ggml_backend_tensor_get(kc, kn.data(), 0, kn.size() * sizeof(float));
                    ggml_backend_tensor_get(vc, vn.data(), 0, vn.size() * sizeof(float));
                }
            }
            if (gctx) { ggml_free(gctx); }
            if (b) { ggml_backend_buffer_free(b); }
            ggml_free(cl);
            if (!ok) { err_out = "DFlash2 inject layer compute failed"; return SpecStatus::InternalError; }
            for (size_t i = 0; i < n_tokens; ++i) {
                const size_t dst = static_cast<size_t>(positions[i]) * static_cast<size_t>(kv_stride);
                std::memcpy(skv.k[static_cast<size_t>(il)].data() + dst, kn.data() + i * kv_stride, kv_stride * sizeof(float));
                std::memcpy(skv.v[static_cast<size_t>(il)].data() + dst, vn.data() + i * kv_stride, kv_stride * sizeof(float));
                skv.n_used = std::max(skv.n_used, positions[i] + 1);
            }
        }
        return SpecStatus::Ok;
    }

    SpecStatus propose(
            int32_t seq_id, const std::vector<int32_t> &, int32_t next_tok, int32_t cur_pos,
            size_t max_k, std::vector<int32_t> & out_draft, std::string & err_out) override {
        const auto t0 = std::chrono::steady_clock::now();
        out_draft.clear();
        if (seq_id < 0 || seq_id >= cfg_.n_seq_max || max_k == 0 || cur_pos < 0) {
            err_out = "invalid args to DFlash2 propose";
            return SpecStatus::InvalidArgument;
        }
        const int32_t bsz = info_.block_size;
        if (cur_pos + bsz > cfg_.n_ctx) {
            err_out = "DFlash2 block exceeds draft n_ctx";
            return SpecStatus::InvalidArgument;
        }
        const ggml_tensor * emb_src = tok_embd_ ? tok_embd_ : ext_tok_embd_;
        const ggml_tensor * out_src = output_ ? output_ : ext_output_;
        if (!emb_src || !out_src) {
            err_out = "DFlash2 requires own or target-borrowed token_embd and output tensors";
            return SpecStatus::InvalidArgument;
        }
        // Build block input [anchor, 0, ..., 0] at positions [cur_pos..cur_pos+bsz-1].
        std::vector<int32_t> btoks(static_cast<size_t>(bsz), 0);
        btoks[0] = next_tok;
        std::vector<int32_t> bpos(static_cast<size_t>(bsz));
        for (int32_t i = 0; i < bsz; ++i) { bpos[static_cast<size_t>(i)] = cur_pos + i; }

        std::vector<float> cur_h;
        if (!detail::read_tok_embd_rows(emb_src, btoks.data(), btoks.size(), info_.n_embd, cur_h, err_out)) {
            return SpecStatus::InvalidArgument;
        }
        if (tok_norm_ || info_.embd_scale != 0.0f) {
            ggml_context * cn = ggml_init({ggml_tensor_overhead() * 16u + 4096u, nullptr, true});
            ggml_tensor * x = ggml_new_tensor_2d(cn, GGML_TYPE_F32, info_.n_embd, bsz);
            ggml_tensor * y = tok_norm_ ? detail::rms_norm_op(cn, x, tok_norm_, info_.rms_eps) : x;
            if (info_.embd_scale != 0.0f) { y = ggml_scale(cn, y, info_.embd_scale); }
            std::vector<float> tmp(cur_h.size());
            const bool ok = detail::compute_and_extract(exec_be_, cn, y, {{x, std::move(cur_h)}}, {{y, tmp.data()}}, err_out, &pool_);
            ggml_free(cn);
            if (!ok) { return SpecStatus::InternalError; }
            cur_h.swap(tmp);
        }

        const auto & skv = seqs_[static_cast<size_t>(seq_id)];
        const int32_t ne = info_.n_embd, hd = info_.head_dim, nh = info_.n_head, nhkv = info_.n_head_kv;
        const int32_t kv_stride = nhkv * hd;
        const int32_t n_kv_tot = cur_pos + bsz;
        const float kq_scale = info_.attn_scale != 0.0f ? info_.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        // Non-causal inside current block [cur_pos..cur_pos+bsz-1], sees all injected [0..cur_pos-1].
        std::vector<float> mask(static_cast<size_t>(n_kv_tot) * static_cast<size_t>(bsz), 0.0f);

        for (int32_t il = 0; il < info_.n_layers; ++il) {
            const auto & lw = layers_[static_cast<size_t>(il)];
            std::vector<float> q_buf(static_cast<size_t>(nh * hd * bsz));
            std::vector<float> k_blk(static_cast<size_t>(kv_stride * bsz));
            std::vector<float> v_blk(static_cast<size_t>(kv_stride * bsz));
            std::vector<float> dyn_a(static_cast<size_t>(lw.attn_conv_proj->ne[1] * bsz));
            {
                ggml_context * c1 = ggml_init({ggml_tensor_overhead() * 128u + 8192u, nullptr, true});
                ggml_tensor * xl = ggml_new_tensor_2d(c1, GGML_TYPE_F32, ne, bsz);
                ggml_tensor * pp = ggml_new_tensor_1d(c1, GGML_TYPE_I32, bsz);
                ggml_tensor * nn = detail::rms_norm_op(c1, xl, lw.attn_norm, info_.rms_eps);
                ggml_tensor * da = ggml_mul_mat(c1, lw.attn_conv_proj, nn);
                nn = build_dflash2_conv_op(c1, nn, da, lw.attn_conv_base, 0, bsz, info_.conv_kernel_size, info_.conv_group_size);
                ggml_tensor * qc = ggml_rope_ext(c1, detail::rms_norm_op(c1, ggml_reshape_3d(c1, ggml_mul_mat(c1, lw.wq, nn), hd, nh, bsz), lw.q_norm, info_.rms_eps),
                                                 pp, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, info_.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor * kc_raw = ggml_reshape_3d(c1, ggml_mul_mat(c1, lw.wk, nn), hd, nhkv, bsz);
                ggml_tensor * vc = lw.wv ? ggml_reshape_3d(c1, ggml_mul_mat(c1, lw.wv, nn), hd, nhkv, bsz) : ggml_rms_norm(c1, kc_raw, info_.rms_eps);
                ggml_tensor * kc = ggml_rope_ext(c1, detail::rms_norm_op(c1, kc_raw, lw.k_norm, info_.rms_eps),
                                                 pp, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, info_.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c1, exec_be_);
                ggml_context * g1 = ggml_init({ggml_tensor_overhead() * 96u + ggml_graph_overhead() + 4096u, nullptr, true});
                bool ok = (b != nullptr && g1 != nullptr);
                if (ok) {
                    ggml_backend_tensor_set(xl, cur_h.data(), 0, cur_h.size() * sizeof(float));
                    ggml_backend_tensor_set(pp, bpos.data(), 0, bpos.size() * sizeof(int32_t));
                    ggml_cgraph * gf = ggml_new_graph(g1);
                    ggml_build_forward_expand(gf, qc);
                    ggml_build_forward_expand(gf, kc);
                    ggml_build_forward_expand(gf, vc);
                    ggml_build_forward_expand(gf, da);
                    ok = (ggml_backend_graph_compute(exec_be_, gf) == GGML_STATUS_SUCCESS);
                    if (ok) {
                        ggml_backend_tensor_get(qc, q_buf.data(), 0, q_buf.size() * sizeof(float));
                        ggml_backend_tensor_get(kc, k_blk.data(), 0, k_blk.size() * sizeof(float));
                        ggml_backend_tensor_get(vc, v_blk.data(), 0, v_blk.size() * sizeof(float));
                        ggml_backend_tensor_get(da, dyn_a.data(), 0, dyn_a.size() * sizeof(float));
                    }
                }
                if (g1) { ggml_free(g1); }
                if (b) { ggml_backend_buffer_free(b); }
                ggml_free(c1);
                if (!ok) { err_out = "DFlash2 layer stage 1 failed"; return SpecStatus::InternalError; }
            }
            // Concatenate injected prefix KV [0..cur_pos-1] with ephemeral block KV (does NOT mutate draft cache).
            std::vector<float> k_all(static_cast<size_t>(n_kv_tot * kv_stride));
            std::vector<float> v_all(static_cast<size_t>(n_kv_tot * kv_stride));
            if (cur_pos > 0) {
                std::memcpy(k_all.data(), skv.k[static_cast<size_t>(il)].data(), static_cast<size_t>(cur_pos * kv_stride) * sizeof(float));
                std::memcpy(v_all.data(), skv.v[static_cast<size_t>(il)].data(), static_cast<size_t>(cur_pos * kv_stride) * sizeof(float));
            }
            std::memcpy(k_all.data() + static_cast<size_t>(cur_pos * kv_stride), k_blk.data(), k_blk.size() * sizeof(float));
            std::memcpy(v_all.data() + static_cast<size_t>(cur_pos * kv_stride), v_blk.data(), v_blk.size() * sizeof(float));

            std::vector<float> next_h(cur_h.size());
            ggml_context * c2 = ggml_init({ggml_tensor_overhead() * 256u + 16384u, nullptr, true});
            ggml_tensor * xl = ggml_new_tensor_2d(c2, GGML_TYPE_F32, ne, bsz);
            ggml_tensor * qt = ggml_new_tensor_3d(c2, GGML_TYPE_F32, hd, nh, bsz);
            ggml_tensor * kt = ggml_new_tensor_3d(c2, GGML_TYPE_F32, hd, nhkv, n_kv_tot);
            ggml_tensor * vt = ggml_new_tensor_3d(c2, GGML_TYPE_F32, hd, nhkv, n_kv_tot);
            ggml_tensor * mt = ggml_new_tensor_2d(c2, GGML_TYPE_F32, n_kv_tot, bsz);
            ggml_tensor * dat = ggml_new_tensor_2d(c2, GGML_TYPE_F32, lw.attn_conv_proj->ne[1], bsz);
            ggml_tensor * qp = ggml_permute(c2, qt, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_permute(c2, kt, 0, 2, 1, 3);
            ggml_tensor * vp = ggml_cont(c2, ggml_permute(c2, vt, 1, 2, 0, 3));
            ggml_tensor * kq = ggml_soft_max_ext(c2, ggml_mul_mat(c2, kp, qp), mt, kq_scale, 0.0f);
            ggml_tensor * ao = ggml_mul_mat(c2, lw.wo, ggml_cont_2d(c2, ggml_permute(c2, ggml_mul_mat(c2, vp, kq), 0, 2, 1, 3), hd * nh, bsz));
            ao = build_dflash2_conv_op(c2, ao, dat, lw.attn_conv_base, 1, bsz, info_.conv_kernel_size, info_.conv_group_size);
            if (lw.attn_post_norm) { ao = detail::rms_norm_op(c2, ao, lw.attn_post_norm, info_.rms_eps); }
            ggml_tensor * ffn_inp = ggml_add(c2, ao, xl);
            ggml_tensor * fn = detail::rms_norm_op(c2, ffn_inp, lw.ffn_norm, info_.rms_eps);
            ggml_tensor * df = ggml_mul_mat(c2, lw.ffn_conv_proj, fn);
            fn = build_dflash2_conv_op(c2, fn, df, lw.ffn_conv_base, 0, bsz, info_.conv_kernel_size, info_.conv_group_size);
            ggml_tensor * gate = ggml_mul_mat(c2, lw.ffn_gate, fn);
            gate = (info_.hidden_act == 1) ? ggml_gelu(c2, gate) : ggml_silu(c2, gate);
            ggml_tensor * ffn = ggml_mul_mat(c2, lw.ffn_down, ggml_mul(c2, gate, ggml_mul_mat(c2, lw.ffn_up, fn)));
            ffn = build_dflash2_conv_op(c2, ffn, df, lw.ffn_conv_base, 1, bsz, info_.conv_kernel_size, info_.conv_group_size);
            if (lw.ffn_post_norm) { ffn = detail::rms_norm_op(c2, ffn, lw.ffn_post_norm, info_.rms_eps); }
            ggml_tensor * lo = ggml_add(c2, ffn, ffn_inp);
            if (lw.out_scale) { lo = ggml_mul(c2, lo, lw.out_scale); }
            const bool ok = detail::compute_and_extract(
                exec_be_, c2, lo,
                {{xl, cur_h}, {qt, std::move(q_buf)}, {kt, std::move(k_all)}, {vt, std::move(v_all)}, {mt, mask}, {dat, std::move(dyn_a)}},
                {{lo, next_h.data()}}, err_out, &pool_);
            ggml_free(c2);
            if (!ok) { return SpecStatus::InternalError; }
            cur_h.swap(next_h);
        }

        // Final norm -> logits -> pairwise selector lattice (dflash2.cpp:120-213) -> CPU DP walk.
        const int32_t tk = info_.selector_top_k;
        const int32_t rank = info_.selector_rank;
        const size_t nv = static_cast<size_t>(info_.n_vocab);
        std::vector<float> logits(nv * static_cast<size_t>(bsz), -INFINITY);
        std::vector<float> gate_buf(static_cast<size_t>(rank) * static_cast<size_t>(bsz));
        {
            ggml_context * cf = ggml_init({ggml_tensor_overhead() * 48u + 4096u, nullptr, true});
            ggml_tensor * x = ggml_new_tensor_2d(cf, GGML_TYPE_F32, ne, bsz);
            ggml_tensor * rn = detail::rms_norm_op(cf, x, out_norm_, info_.rms_eps);
            ggml_tensor * gt = ggml_mul_mat(cf, sel_hid_, rn);
            const bool direct_out = detail::tensor_matches_backend(out_src, exec_be_);
            std::vector<float> d_lg(static_cast<size_t>(info_.n_draft_vocab) * static_cast<size_t>(bsz));
            std::vector<float> rn_buf;
            bool ok = false;
            if (direct_out) {
                ggml_tensor * lg = ggml_mul_mat(cf, const_cast<ggml_tensor *>(out_src), rn);
                if (info_.logit_scale != 0.0f) { lg = ggml_scale(cf, lg, info_.logit_scale); }
                if (info_.logit_softcap > 0.0f && !info_.softcap_post) {
                    lg = ggml_scale(cf, ggml_tanh(cf, ggml_scale(cf, lg, 1.0f / info_.logit_softcap)), info_.logit_softcap);
                }
                ok = detail::compute_and_extract(
                    exec_be_, cf, lg, {{x, std::move(cur_h)}}, {{lg, d_lg.data()}, {gt, gate_buf.data()}}, err_out, &pool_);
            } else {
                rn_buf.resize(static_cast<size_t>(ne) * static_cast<size_t>(bsz));
                ok = detail::compute_and_extract(
                    exec_be_, cf, gt, {{x, std::move(cur_h)}}, {{rn, rn_buf.data()}, {gt, gate_buf.data()}}, err_out, &pool_);
            }
            ggml_free(cf);
            if (!ok) { return SpecStatus::InternalError; }
            if (!direct_out) {
                if (!detail::project_external_output(out_src, rn_buf.data(), ne, static_cast<size_t>(bsz), d_lg.data(), cpu_be_, ext_out_be_, &pool_, err_out)) {
                    return SpecStatus::InternalError;
                }
                for (float & v : d_lg) {
                    if (info_.logit_scale != 0.0f) { v *= info_.logit_scale; }
                    if (info_.logit_softcap > 0.0f && !info_.softcap_post) {
                        v = info_.logit_softcap * std::tanh(v / info_.logit_softcap);
                    }
                }
            }
            if (info_.has_d2t) {
                for (int32_t p = 0; p < bsz; ++p) {
                    for (int32_t j = 0; j < info_.n_draft_vocab; ++j) {
                        logits[static_cast<size_t>(p) * nv + static_cast<size_t>(d2t_host_[static_cast<size_t>(j)])] =
                            d_lg[static_cast<size_t>(p) * static_cast<size_t>(info_.n_draft_vocab) + static_cast<size_t>(j)];
                    }
                }
            } else {
                const size_t dv = static_cast<size_t>(info_.n_draft_vocab);
                const size_t copy_n = std::min(nv, dv);
                for (int32_t p = 0; p < bsz; ++p) {
                    std::memcpy(logits.data() + static_cast<size_t>(p) * nv,
                                d_lg.data() + static_cast<size_t>(p) * dv,
                                copy_n * sizeof(float));
                }
            }
        }
        if (!detail::check_finite(gate_buf.data(), gate_buf.size())) {
            err_out = "non-finite DFlash2 selector gate";
            return SpecStatus::InternalError;
        }
        // Compute top-k candidate IDs & unary scores per slot on CPU, and score pairs via exact bilinear weights.
        std::vector<float> cand_ids(static_cast<size_t>(bsz * tk), 0.0f);
        std::vector<float> unary(static_cast<size_t>(bsz * tk), -INFINITY);
        std::vector<int32_t> idx(nv);
        for (int32_t p = 0; p < bsz; ++p) {
            const float * row = logits.data() + static_cast<size_t>(p) * nv;
            std::iota(idx.begin(), idx.end(), 0);
            const int32_t take = std::min<int32_t>(tk, static_cast<int32_t>(nv));
            std::partial_sort(idx.begin(), idx.begin() + take, idx.end(),
                              [row](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int32_t j = 0; j < take; ++j) {
                cand_ids[static_cast<size_t>(p * tk + j)] = static_cast<float>(idx[static_cast<size_t>(j)]);
                unary[static_cast<size_t>(p * tk + j)] = row[static_cast<size_t>(idx[static_cast<size_t>(j)])];
            }
        }
        // Fetch unique selector_prev / selector_next rows safely via ggml_backend_tensor_get helper.
        std::vector<float> pair_scores(static_cast<size_t>(bsz * tk * tk), 0.0f);
        std::vector<int32_t> prev_ids, next_ids;
        prev_ids.reserve(static_cast<size_t>(1 + (bsz - 1) * tk));
        next_ids.reserve(static_cast<size_t>((bsz - 1) * tk));
        auto add_uid = [](std::vector<int32_t> & v, int32_t id, int64_t lim) {
            if (id >= 0 && id < lim && std::find(v.begin(), v.end(), id) == v.end()) { v.push_back(id); }
        };
        add_uid(prev_ids, next_tok, sel_prev_->ne[1]);
        for (int32_t p = 1; p < bsz; ++p) {
            for (int32_t j = 0; j < tk; ++j) {
                const int32_t cid = static_cast<int32_t>(std::llround(cand_ids[static_cast<size_t>(p * tk + j)]));
                add_uid(next_ids, cid, sel_next_->ne[1]);
                if (p + 1 < bsz) { add_uid(prev_ids, cid, sel_prev_->ne[1]); }
            }
        }
        std::vector<float> prev_mat, next_mat;
        if ((!prev_ids.empty() && !detail::read_tok_embd_rows(sel_prev_, prev_ids.data(), prev_ids.size(), rank, prev_mat, err_out)) ||
            (!next_ids.empty() && !detail::read_tok_embd_rows(sel_next_, next_ids.data(), next_ids.size(), rank, next_mat, err_out))) {
            return SpecStatus::InternalError;
        }
        const std::vector<float> zero_row(static_cast<size_t>(rank), 0.0f);
        auto find_row = [&](const std::vector<int32_t> & ids, const std::vector<float> & mat, int32_t id) -> const float * {
            auto it = std::find(ids.begin(), ids.end(), id);
            return (it == ids.end()) ? zero_row.data() : (mat.data() + static_cast<size_t>(it - ids.begin()) * static_cast<size_t>(rank));
        };
        for (int32_t p = 1; p < bsz; ++p) {
            const float * gp = gate_buf.data() + static_cast<size_t>(p * rank);
            float * smat = pair_scores.data() + static_cast<size_t>(p * tk * tk);
            for (int32_t i = 0; i < tk; ++i) {
                const int32_t pid = (p == 1) ? next_tok : static_cast<int32_t>(std::llround(cand_ids[static_cast<size_t>((p - 1) * tk + i)]));
                const float * pr = find_row(prev_ids, prev_mat, pid);
                for (int32_t j = 0; j < tk; ++j) {
                    const int32_t cid = static_cast<int32_t>(std::llround(cand_ids[static_cast<size_t>(p * tk + j)]));
                    const float * nr = find_row(next_ids, next_mat, cid);
                    double dot = 0.0;
                    for (int32_t r = 0; r < rank; ++r) {
                        dot += static_cast<double>(pr[static_cast<size_t>(r)]) *
                               static_cast<double>(gp[static_cast<size_t>(r)]) *
                               static_cast<double>(nr[static_cast<size_t>(r)]);
                    }
                    float s = static_cast<float>(dot) + unary[static_cast<size_t>(p * tk + j)];
                    if (info_.softcap_post && info_.logit_softcap > 0.0f) {
                        s = info_.logit_softcap * std::tanh(s / info_.logit_softcap);
                    }
                    smat[static_cast<size_t>(i * tk + j)] = s;
                }
            }
        }
        auto path = dflash2_dp_path_walk(bsz, tk, cand_ids.data(), pair_scores.data());
        const size_t take = std::min(max_k, path.size());
        out_draft.assign(path.begin(), path.begin() + static_cast<std::ptrdiff_t>(take));
        last_draft_us_ = df_elapsed_us(t0, std::chrono::steady_clock::now());
        return SpecStatus::Ok;
    }

    SpecStatus rollback(int32_t seq_id, int32_t n_past, std::string & err_out) override {
        if (seq_id < 0 || seq_id >= cfg_.n_seq_max || n_past < 0) {
            err_out = "invalid DFlash2 rollback args";
            return SpecStatus::InvalidArgument;
        }
        auto & skv = seqs_[static_cast<size_t>(seq_id)];
        if (n_past < skv.n_used) {
            const size_t kv_stride = static_cast<size_t>(info_.n_head_kv * info_.head_dim);
            const size_t beg = static_cast<size_t>(n_past) * kv_stride;
            const size_t end = static_cast<size_t>(skv.n_used) * kv_stride;
            for (int32_t il = 0; il < info_.n_layers; ++il) {
                std::fill(skv.k[static_cast<size_t>(il)].begin() + beg, skv.k[static_cast<size_t>(il)].begin() + end, 0.0f);
                std::fill(skv.v[static_cast<size_t>(il)].begin() + beg, skv.v[static_cast<size_t>(il)].begin() + end, 0.0f);
            }
            skv.n_used = n_past;
        }
        return SpecStatus::Ok;
    }

    void reset_seq(int32_t seq_id) override {
        std::string ignored;
        if (seq_id == -1) {
            for (int32_t s = 0; s < cfg_.n_seq_max; ++s) { rollback(s, 0, ignored); }
        } else {
            rollback(seq_id, 0, ignored);
        }
    }

    uint64_t last_draft_us() const override { return last_draft_us_; }
    BufferPoolStats pool_stats() const override { return pool_.stats(); }

private:
    struct Layer {
        ggml_tensor * attn_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr;
        ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
        ggml_tensor * attn_post_norm = nullptr, * ffn_norm = nullptr;
        ggml_tensor * ffn_gate = nullptr, * ffn_up = nullptr, * ffn_down = nullptr;
        ggml_tensor * ffn_post_norm = nullptr, * out_scale = nullptr;
        ggml_tensor * attn_conv_base = nullptr, * attn_conv_proj = nullptr;
        ggml_tensor * ffn_conv_base = nullptr, * ffn_conv_proj = nullptr;
    };
    struct SeqKv {
        int32_t n_used = 0;
        std::vector<std::vector<float>> k, v;
    };

    void free_all() {
        pool_.destroy_all();
        if (wbuf_) { ggml_backend_buffer_free(wbuf_); wbuf_ = nullptr; }
        if (wctx_) { ggml_free(wctx_); wctx_ = nullptr; }
        if (owns_exec_be_ && exec_be_) { ggml_backend_free(exec_be_); }
        exec_be_ = nullptr;
        exec_dev_ = nullptr;
        owns_exec_be_ = false;
        use_gpu_ = false;
        if (ext_out_be_) { ggml_backend_free(ext_out_be_); ext_out_be_ = nullptr; }
        if (cpu_be_) { ggml_backend_free(cpu_be_); cpu_be_ = nullptr; }
        gguf_.reset();
    }

    DFlash2Config cfg_{};
    DFlash2Info info_{};
    SpecCapabilities caps_{};
    std::unique_ptr<NativeGgufModel> gguf_;
    ggml_backend_dev_t cpu_dev_ = nullptr;
    ggml_backend_t cpu_be_ = nullptr;
    ggml_backend_dev_t exec_dev_ = nullptr;
    ggml_backend_t exec_be_ = nullptr;
    ggml_backend_t ext_out_be_ = nullptr;
    bool owns_exec_be_ = false;
    bool use_gpu_ = false;
    ggml_context * wctx_ = nullptr;
    ggml_backend_buffer_t wbuf_ = nullptr;
    ZwaanBufferPool pool_{0};
    ggml_tensor * fc_ = nullptr, * enc_norm_ = nullptr, * out_norm_ = nullptr;
    ggml_tensor * sel_prev_ = nullptr, * sel_next_ = nullptr, * sel_hid_ = nullptr;
    ggml_tensor * tok_embd_ = nullptr, * tok_norm_ = nullptr, * output_ = nullptr, * d2t_ = nullptr;
    const ggml_tensor * ext_tok_embd_ = nullptr, * ext_output_ = nullptr;
    std::vector<int64_t> d2t_host_;
    std::vector<Layer> layers_;
    std::vector<SeqKv> seqs_;
    uint64_t last_draft_us_ = 0;
};

} // namespace

SpecStatus make_dflash2_drafter(
        const std::string &             gguf_path,
        const DFlash2Config &           cfg,
        const ggml_tensor *             target_tok_embd,
        const ggml_tensor *             target_output,
        std::unique_ptr<ISpecDrafter> & out_drafter,
        std::string &                   err_out) {
    out_drafter.reset();
    auto d = std::make_unique<DFlash2Drafter>();
    SpecStatus st = d->load(gguf_path, cfg, target_tok_embd, target_output, err_out);
    if (st != SpecStatus::Ok) { return st; }
    out_drafter = std::move(d);
    return SpecStatus::Ok;
}

} // namespace zwaan::native::spec
