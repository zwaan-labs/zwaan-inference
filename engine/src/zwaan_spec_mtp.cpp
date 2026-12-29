// Zwaan Native Embedded MTP / NextN Speculative Draft Executor (C3c).
// Pure libggml + NativeGgufModel zero-copy host-streaming + ZwaanBufferPool scratch.

#include "zwaan_spec_mtp.h"
#include "zwaan_arch_ops.h"
#include "zwaan_backend_loader.h"
#include "zwaan_hybrid_ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace zwaan::native::spec {

namespace {

uint64_t elapsed_us_mtp(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
    }
    return true;
}

int32_t argmax_f32_mtp(const float * p, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (p[i] > p[best]) { best = i; }
    }
    return best;
}

size_t estimate_scratch_bytes(const MtpModelInfo & info, int32_t n_tokens, int32_t n_kv) {
    const size_t hc = static_cast<size_t>(std::max<int32_t>(1, info.hc_count));
    const size_t ne = static_cast<size_t>(std::max<int32_t>(1, info.n_embd));
    const size_t nv = static_cast<size_t>(std::max<int32_t>(1, info.n_vocab));
    const size_t nf = static_cast<size_t>(std::max<int32_t>(1, info.n_ff));
    const size_t nh = static_cast<size_t>(std::max<int32_t>(1, info.n_head));
    const size_t hd = static_cast<size_t>(std::max<int32_t>(1, info.head_dim));
    const size_t nt = static_cast<size_t>(std::max<int32_t>(1, n_tokens));
    const size_t nk = static_cast<size_t>(std::max<int32_t>(1, n_kv));

    const size_t meta_bytes = 512u * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false);
    const size_t per_tok = (ne * hc * 24u + nf * 12u + nh * hd * 12u + nv * 2u + nh * nk * 2u) * sizeof(float);
    const size_t min_bytes = 4ULL << 20;
    return std::max<size_t>(min_bytes, meta_bytes + nt * per_tok + (2ULL << 20));
}

MtpLayoutKind detect_layout(const NativeGgufModel & gguf, const ModelArchDesc & arch, int32_t trunk_layers) {
    const std::string p0 = "blk." + std::to_string(trunk_layers) + ".";
    const bool has_hc_head =
        gguf.find_tensor(p0 + "nextn.hc_head_norm.weight") != nullptr ||
        gguf.find_tensor(p0 + "nextn.hc_head_down.weight") != nullptr ||
        gguf.find_tensor(p0 + "nextn.hc_head_up.weight") != nullptr;
    if (arch.kind == ArchKind::Qwen4Exp || (arch.hc.enabled && has_hc_head)) {
        return MtpLayoutKind::Qwen4HyperConn;
    }
    return MtpLayoutKind::SharedHead;
}

ggml_tensor * build_mtp_gqa_attn(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        ggml_tensor *         cur,
        const LayerWeights &  lw,
        const ModelArchDesc & arch,
        ggml_tensor *         inp_pos,
        ggml_tensor *         inp_kv_idxs,
        ggml_tensor *         inp_mask,
        ggml_tensor *         k_slab,
        ggml_tensor *         v_slab,
        int32_t               seq_id,
        int32_t               n_ctx,
        int32_t               n_kv,
        int64_t               hd_k,
        int64_t               hd_v,
        bool                  gated_q_proj,
        int32_t               n_tokens,
        int32_t               layer_idx) {
    const int64_t n_head    = arch.n_head;
    const int64_t n_head_kv = arch.n_head_kv;
    const float   kq_scale  = (arch.attn_scale > 0.0f)
        ? arch.attn_scale
        : (1.0f / std::sqrt(static_cast<float>(hd_k)));

    ggml_tensor * q_cur = nullptr;
    ggml_tensor * gate  = nullptr;
    if (gated_q_proj) {
        ggml_tensor * qg = ggml_mul_mat(ctx, lw.wq, cur);
        const size_t es = ggml_element_size(qg);
        q_cur = ggml_view_3d(ctx, qg, hd_k, n_head, n_tokens,
                             es * hd_k * 2, es * hd_k * 2 * n_head, 0);
        gate  = ggml_view_3d(ctx, qg, hd_k, n_head, n_tokens,
                             es * hd_k * 2, es * hd_k * 2 * n_head, es * hd_k);
        gate  = ggml_cont_2d(ctx, gate, hd_k * n_head, n_tokens);
    } else {
        ggml_tensor * q = ggml_mul_mat(ctx, lw.wq, cur);
        if (lw.bq) { q = ggml_add(ctx, q, lw.bq); }
        q_cur = ggml_reshape_3d(ctx, q, hd_k, n_head, n_tokens);
    }

    ggml_tensor * k = ggml_mul_mat(ctx, lw.wk, cur);
    ggml_tensor * v = ggml_mul_mat(ctx, lw.wv, cur);
    if (lw.bk) { k = ggml_add(ctx, k, lw.bk); }
    if (lw.bv) { v = ggml_add(ctx, v, lw.bv); }
    ggml_tensor * k_cur = ggml_reshape_3d(ctx, k, hd_k, n_head_kv, n_tokens);
    ggml_tensor * v_cur = ggml_reshape_3d(ctx, v, hd_v, n_head_kv, n_tokens);

    if (lw.attn_q_norm) {
        q_cur = ops::build_qk_norm(ctx, q_cur, lw.attn_q_norm, NormKind::RmsNorm,
                                   arch.norm_eps, hd_k, n_head, n_tokens, lw.attn_q_norm_b);
    }
    if (lw.attn_k_norm) {
        k_cur = ops::build_qk_norm(ctx, k_cur, lw.attn_k_norm, NormKind::RmsNorm,
                                   arch.norm_eps, hd_k, n_head_kv, n_tokens, lw.attn_k_norm_b);
    }

    int32_t rsecs[4] = {
        static_cast<int32_t>(arch.hybrid.rope_sections[0]),
        static_cast<int32_t>(arch.hybrid.rope_sections[1]),
        static_cast<int32_t>(arch.hybrid.rope_sections[2]),
        static_cast<int32_t>(arch.hybrid.rope_sections[3]),
    };
    const int32_t * rsecs_ptr = (arch.rope_mode == RopeMode::Imrope) ? rsecs : nullptr;
    const int64_t rdim = arch.rope_dim > 0 ? arch.rope_dim : hd_k;
    q_cur = ops::build_rope(ctx, q_cur, inp_pos, lw.rope_freqs, arch.rope_mode,
                            rdim, arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale,
                            rsecs_ptr, &arch.rope_scaling);
    k_cur = ops::build_rope(ctx, k_cur, inp_pos, lw.rope_freqs, arch.rope_mode,
                            rdim, arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale,
                            rsecs_ptr, &arch.rope_scaling);

    ggml_tensor * k_flat = ggml_reshape_2d(ctx, k_cur, hd_k * n_head_kv, n_tokens);
    ggml_tensor * v_flat = ggml_reshape_2d(ctx, v_cur, hd_v * n_head_kv, n_tokens);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_slab, k_flat, inp_kv_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_slab, v_flat, inp_kv_idxs));

    const size_t seq_off_k = static_cast<size_t>(seq_id) * static_cast<size_t>(n_ctx) * k_slab->nb[1];
    const size_t seq_off_v = static_cast<size_t>(seq_id) * static_cast<size_t>(n_ctx) * v_slab->nb[1];
    const size_t kes = ggml_element_size(k_slab);
    const size_t ves = ggml_element_size(v_slab);
    ggml_tensor * k_read = ggml_view_4d(ctx, k_slab, hd_k, n_head_kv, n_kv, 1,
                                        static_cast<size_t>(hd_k) * kes, k_slab->nb[1],
                                        k_slab->nb[1] * static_cast<size_t>(n_kv), seq_off_k);
    ggml_tensor * v_read = ggml_view_4d(ctx, v_slab, hd_v, n_head_kv, n_kv, 1,
                                        static_cast<size_t>(hd_v) * ves, v_slab->nb[1],
                                        v_slab->nb[1] * static_cast<size_t>(n_kv), seq_off_v);

    ggml_tensor * q4 = ggml_view_4d(ctx, q_cur, hd_k, n_head, n_tokens, 1,
                                    q_cur->nb[1], q_cur->nb[2], q_cur->nb[2] * static_cast<size_t>(n_tokens), 0);
    ggml_tensor * q_perm = ggml_permute(ctx, q4, 0, 2, 1, 3);
    ggml_tensor * k_perm = ggml_permute(ctx, k_read, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, v_read, 0, 2, 1, 3);

    ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
    ggml_prec_set_acc(kq, GGML_PREC_F32);
    kq = ggml_soft_max_ext(ctx, kq, inp_mask, kq_scale, 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v_perm)), kq);
    ggml_tensor * attn = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd_v * n_head, n_tokens);
    if (gate) {
        attn = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate));
    }
    ggml_tensor * out = ggml_mul_mat(ctx, lw.wo, attn);
    if (lw.bo) { out = ggml_add(ctx, out, lw.bo); }
    ops::set_indexed_name(out, "mtp_attn_out", layer_idx);
    return out;
}

} // namespace

NativeMtpExecutor::~NativeMtpExecutor() {
    if (pool_) {
        for (const auto & h : kv_handles_) {
            if (h.valid()) { pool_->release(h); }
        }
    }
    kv_handles_.clear();
    if (meta_ctx_) {
        ggml_free(meta_ctx_);
        meta_ctx_ = nullptr;
    }
    for (ggml_backend_buffer_t b : weight_wrappers_) {
        if (b) { ggml_backend_buffer_free(b); }
    }
    weight_wrappers_.clear();
    if (cpu_be_) {
        ggml_backend_free(cpu_be_);
        cpu_be_ = nullptr;
    }
}

MtpStatus NativeMtpExecutor::load(
        const NativeGgufModel &              gguf,
        const ModelArchDesc &                trunk_arch,
        const MtpConfig &                    cfg,
        ZwaanBufferPool &                    pool,
        std::unique_ptr<NativeMtpExecutor> & out,
        std::string &                        err_out) {
    out.reset();
    err_out.clear();
    if (cfg.n_ctx <= 0 || cfg.n_seq_max <= 0 || cfg.n_threads <= 0) {
        err_out = "invalid MtpConfig (n_ctx, n_seq_max, n_threads must be > 0)";
        return MtpStatus::InvalidArgument;
    }
    const auto & meta = gguf.metadata();
    if (meta.nextn_predict_layers <= 0) {
        err_out = "model has no embedded NextN/MTP layers (nextn_predict_layers == 0)";
        return MtpStatus::Unsupported;
    }
    int64_t trunk_layers = 0;
    if (!resolve_trunk_layers(meta, trunk_layers, err_out)) {
        return MtpStatus::InvalidArgument;
    }
    if (trunk_arch.n_layers > 0 && trunk_arch.n_layers != trunk_layers) {
        err_out = "trunk_arch.n_layers (" + std::to_string(trunk_arch.n_layers) +
                  ") != resolved trunk_layers (" + std::to_string(trunk_layers) + ")";
        return MtpStatus::InvalidArgument;
    }
    if (!gguf.is_mapped()) {
        err_out = "NativeMtpExecutor requires lazy-mapped NativeGgufModel for zero-copy CPU host-streaming";
        return MtpStatus::Unsupported;
    }
    if (trunk_arch.n_embd <= 0 || trunk_arch.n_vocab <= 0 || trunk_arch.n_head <= 0 || trunk_arch.n_head_kv <= 0) {
        err_out = "invalid trunk_arch dimensions for MTP executor";
        return MtpStatus::InvalidArgument;
    }

    const int64_t n_nextn = meta.nextn_predict_layers;
    const MtpLayoutKind layout = detect_layout(gguf, trunk_arch, static_cast<int32_t>(trunk_layers));
    const int64_t hc = (layout == MtpLayoutKind::Qwen4HyperConn) ? trunk_arch.hc.count : 0;
    if (layout == MtpLayoutKind::Qwen4HyperConn && hc <= 0) {
        err_out = "Qwen4HyperConn MTP requires trunk_arch.hc.count > 0";
        return MtpStatus::InvalidArgument;
    }

    const int64_t hd_k = trunk_arch.head_dim_k > 0 ? trunk_arch.head_dim_k : (trunk_arch.n_embd / trunk_arch.n_head);
    const int64_t hd_v = trunk_arch.head_dim_v > 0 ? trunk_arch.head_dim_v : hd_k;
    if (hd_k <= 0 || hd_v <= 0) {
        err_out = "invalid MTP attention head dimensions";
        return MtpStatus::InvalidArgument;
    }
    const int64_t n_embd_k_gqa = trunk_arch.n_head_kv * hd_k;
    const int64_t n_embd_v_gqa = trunk_arch.n_head_kv * hd_v;
    const int64_t total_kv_rows = static_cast<int64_t>(cfg.n_ctx) * static_cast<int64_t>(cfg.n_seq_max);
    if (total_kv_rows <= 0) {
        err_out = "MTP KV row count overflow";
        return MtpStatus::InvalidArgument;
    }

    auto checked_mul_u64 = [](uint64_t a, uint64_t b, uint64_t & out) -> bool {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
        out = a * b;
        return true;
    };
    const uint64_t kv_dims = static_cast<uint64_t>(n_embd_k_gqa) + static_cast<uint64_t>(n_embd_v_gqa);
    uint64_t kv_per_layer = 0;
    uint64_t kv_total = 0;
    if (n_embd_k_gqa <= 0 || n_embd_v_gqa <= 0 ||
        !checked_mul_u64(kv_dims, static_cast<uint64_t>(total_kv_rows), kv_per_layer) ||
        !checked_mul_u64(kv_per_layer, sizeof(float), kv_per_layer) ||
        !checked_mul_u64(kv_per_layer, static_cast<uint64_t>(n_nextn), kv_total)) {
        err_out = "MTP KV byte size overflow";
        return MtpStatus::InvalidArgument;
    }

    MtpModelInfo info{};
    info.layout_kind    = layout;
    info.arch_name      = trunk_arch.arch_name.empty() ? meta.architecture : trunk_arch.arch_name;
    info.trunk_layers   = static_cast<int32_t>(trunk_layers);
    info.n_nextn_layers = static_cast<int32_t>(n_nextn);
    info.n_embd         = static_cast<int32_t>(trunk_arch.n_embd);
    info.hc_count       = static_cast<int32_t>(hc);
    info.n_vocab        = static_cast<int32_t>(trunk_arch.n_vocab);
    info.n_head         = static_cast<int32_t>(trunk_arch.n_head);
    info.n_head_kv      = static_cast<int32_t>(trunk_arch.n_head_kv);
    info.head_dim       = static_cast<int32_t>(hd_k);
    info.n_ff           = static_cast<int32_t>(trunk_arch.n_ff > 0 ? trunk_arch.n_ff : trunk_arch.moe.n_ff_exp);
    info.kv_bytes       = kv_total;
    const size_t base_scratch = estimate_scratch_bytes(info, 1, std::min<int32_t>(cfg.n_ctx, 64));
    info.scratch_pool_bytes = base_scratch;
    info.mtp_ram_bytes      = kv_total + base_scratch;
    info.mtp_vram_bytes     = 0;

    if (cfg.max_mtp_ram_bytes > 0 && info.mtp_ram_bytes > cfg.max_mtp_ram_bytes) {
        err_out = "MTP memory admission rejected: required RAM " + std::to_string(info.mtp_ram_bytes) +
                  " > max_mtp_ram_bytes " + std::to_string(cfg.max_mtp_ram_bytes);
        return MtpStatus::AdmissionRejected;
    }

    auto exec = std::unique_ptr<NativeMtpExecutor>(new NativeMtpExecutor());
    exec->cfg_                = cfg;
    exec->trunk_arch_         = trunk_arch;
    exec->info_               = info;
    exec->pool_               = &pool;
    exec->hd_k_               = hd_k;
    exec->hd_v_               = hd_v;
    exec->n_embd_k_gqa_       = n_embd_k_gqa;
    exec->n_embd_v_gqa_       = n_embd_v_gqa;
    exec->base_scratch_bytes_ = base_scratch;

    ensure_ggml_backends_loaded();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    exec->cpu_be_ = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    if (!exec->cpu_be_) {
        err_out = "failed to initialize GGML CPU backend for MTP executor";
        return MtpStatus::InternalError;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto set_nt = reg ? reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads")) : nullptr;
    if (set_nt) { set_nt(exec->cpu_be_, cfg.n_threads); }
    exec->cpu_buft_ = ggml_backend_dev_buffer_type(cpu_dev);

    const size_t max_headers = static_cast<size_t>(n_nextn) * 64u + 16u;
    exec->meta_ctx_ = ggml_init({max_headers * ggml_tensor_overhead() + 4096u, nullptr, true});
    if (!exec->meta_ctx_) {
        err_out = "ggml_init failed for MTP tensor headers";
        return MtpStatus::OutOfMemory;
    }

    std::unordered_map<std::string, ggml_tensor *> bound;
    auto bind_tensor = [&](const std::string & name, bool required) -> ggml_tensor * {
        auto it = bound.find(name);
        if (it != bound.end()) { return it->second; }
        const TensorDesc * td = gguf.find_tensor(name);
        if (!td) {
            if (required && err_out.empty()) {
                err_out = "missing required MTP tensor: " + name;
            }
            return nullptr;
        }
        if (td->n_dims == 0 || td->n_dims > 4 || td->quant.type_id < 0) {
            if (err_out.empty()) { err_out = "invalid MTP tensor descriptor: " + name; }
            return nullptr;
        }
        const uint8_t * ptr = gguf.tensor_data(*td);
        if (!ptr || td->nbytes == 0) {
            if (err_out.empty()) { err_out = "unmapped or empty MTP tensor: " + name; }
            return nullptr;
        }
        const ggml_type gtype = static_cast<ggml_type>(td->quant.type_id);
        ggml_tensor * t = ggml_new_tensor(exec->meta_ctx_, gtype, static_cast<int>(td->n_dims), td->ne.data());
        if (!t) {
            if (err_out.empty()) { err_out = "ggml_new_tensor failed for MTP tensor: " + name; }
            return nullptr;
        }
        ggml_set_name(t, name.c_str());
        ggml_backend_buffer_t wrap = ggml_backend_cpu_buffer_from_ptr(const_cast<uint8_t *>(ptr), td->nbytes);
        if (!wrap) {
            if (err_out.empty()) { err_out = "ggml_backend_cpu_buffer_from_ptr failed for: " + name; }
            return nullptr;
        }
        t->buffer = wrap;
        t->data   = const_cast<uint8_t *>(ptr);
        exec->weight_wrappers_.push_back(wrap);
        exec->info_.mtp_weight_bytes += td->nbytes;
        bound.emplace(name, t);
        return t;
    };

    exec->fallback_tok_embd_    = bind_tensor("token_embd.weight", false);
    exec->fallback_output_norm_ = bind_tensor("output_norm.weight", false);
    exec->fallback_output_      = bind_tensor("output.weight", false);
    if (!exec->fallback_output_) { exec->fallback_output_ = exec->fallback_tok_embd_; }

    exec->layers_.resize(static_cast<size_t>(n_nextn));
    for (int64_t off = 0; off < n_nextn; ++off) {
        const int64_t il = trunk_layers + off;
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & ml = exec->layers_[static_cast<size_t>(off)];
        ml.layer_idx = static_cast<int32_t>(il);

        ml.enorm   = bind_tensor(p + "nextn.enorm.weight", true);
        ml.hnorm   = bind_tensor(p + "nextn.hnorm.weight", true);
        ml.eh_proj = bind_tensor(p + "nextn.eh_proj.weight", true);
        if (!err_out.empty()) { return MtpStatus::InvalidArgument; }

        if (ml.eh_proj->ne[0] != 2 * trunk_arch.n_embd || ml.eh_proj->ne[1] != trunk_arch.n_embd) {
            err_out = "invalid shape for " + p + "nextn.eh_proj.weight (expected [2*n_embd, n_embd])";
            return MtpStatus::InvalidArgument;
        }
        if (ml.enorm->ne[0] != trunk_arch.n_embd) {
            err_out = "invalid shape for " + p + "nextn.enorm.weight";
            return MtpStatus::InvalidArgument;
        }
        const int64_t expect_hnorm = (layout == MtpLayoutKind::Qwen4HyperConn)
            ? (trunk_arch.n_embd * hc)
            : trunk_arch.n_embd;
        if (ggml_nelements(ml.hnorm) != expect_hnorm) {
            err_out = "invalid element count for " + p + "nextn.hnorm.weight";
            return MtpStatus::InvalidArgument;
        }

        ml.embed_tokens     = bind_tensor(p + "nextn.embed_tokens.weight", false);
        ml.shared_head_norm = bind_tensor(p + "nextn.shared_head_norm.weight", false);
        ml.shared_head_head = bind_tensor(p + "nextn.shared_head_head.weight", false);
        ml.layer_out_norm   = bind_tensor(p + "layer_out_norm.weight", false);
        if (!ml.embed_tokens) { ml.embed_tokens = exec->fallback_tok_embd_; }
        if (!ml.embed_tokens) {
            err_out = "missing " + p + "nextn.embed_tokens.weight and fallback token_embd.weight";
            return MtpStatus::InvalidArgument;
        }
        if (layout == MtpLayoutKind::Qwen4HyperConn) {
            ml.hc_head_norm = bind_tensor(p + "nextn.hc_head_norm.weight", true);
            ml.hc_head_down = bind_tensor(p + "nextn.hc_head_down.weight", true);
            ml.hc_head_up   = bind_tensor(p + "nextn.hc_head_up.weight", true);
            if (!err_out.empty()) { return MtpStatus::InvalidArgument; }
        } else if (!ml.shared_head_norm) {
            ml.shared_head_norm = ml.layer_out_norm ? ml.layer_out_norm : exec->fallback_output_norm_;
        }
        if (!ml.shared_head_head) { ml.shared_head_head = exec->fallback_output_; }
        if (!ml.shared_head_head) {
            err_out = "missing " + p + "nextn.shared_head_head.weight and fallback output.weight";
            return MtpStatus::InvalidArgument;
        }

        if (gguf.find_tensor(p + "attn_q_a_proj.weight") != nullptr ||
            gguf.find_tensor(p + "attn_q_a.weight") != nullptr) {
            err_out = "MLA attention MTP block at " + p + " is not yet wired";
            return MtpStatus::Unsupported;
        }

        auto & lw = ml.block;
        lw.attn_norm        = bind_tensor(p + "attn_norm.weight", false);
        lw.attn_norm_b      = bind_tensor(p + "attn_norm.bias", false);
        lw.attn_q_norm      = bind_tensor(p + "attn_q_norm.weight", false);
        lw.attn_q_norm_b    = bind_tensor(p + "attn_q_norm.bias", false);
        lw.attn_k_norm      = bind_tensor(p + "attn_k_norm.weight", false);
        lw.attn_k_norm_b    = bind_tensor(p + "attn_k_norm.bias", false);
        lw.wq               = bind_tensor(p + "attn_q.weight", true);
        lw.bq               = bind_tensor(p + "attn_q.bias", false);
        lw.wk               = bind_tensor(p + "attn_k.weight", true);
        lw.bk               = bind_tensor(p + "attn_k.bias", false);
        lw.wv               = bind_tensor(p + "attn_v.weight", true);
        lw.bv               = bind_tensor(p + "attn_v.bias", false);
        lw.wo               = bind_tensor(p + "attn_output.weight", true);
        lw.bo               = bind_tensor(p + "attn_output.bias", false);
        lw.rope_freqs       = bind_tensor(p + "rope_freqs.weight", false);
        lw.ffn_norm         = bind_tensor(p + "ffn_norm.weight", false);
        lw.ffn_norm_b       = bind_tensor(p + "ffn_norm.bias", false);
        lw.hc_attn_norm     = bind_tensor(p + "hc_attn_norm.weight", false);
        lw.hc_attn_down_inj = bind_tensor(p + "hc_attn_down_inject.weight", false);
        lw.hc_attn_down     = bind_tensor(p + "hc_attn_down.weight", false);
        lw.hc_attn_inject   = bind_tensor(p + "hc_attn_inject.weight", false);
        lw.hc_attn_up       = bind_tensor(p + "hc_attn_up.weight", false);
        lw.hc_ffn_norm      = bind_tensor(p + "hc_ffn_norm.weight", false);
        lw.hc_ffn_down_inj  = bind_tensor(p + "hc_ffn_down_inject.weight", false);
        lw.hc_ffn_down      = bind_tensor(p + "hc_ffn_down.weight", false);
        lw.hc_ffn_inject    = bind_tensor(p + "hc_ffn_inject.weight", false);
        lw.hc_ffn_up        = bind_tensor(p + "hc_ffn_up.weight", false);

        lw.ffn_gate_inp = bind_tensor(p + "ffn_gate_inp.weight", false);
        if (lw.ffn_gate_inp) {
            exec->info_.has_moe_mtp = true;
            lw.ffn_gate_inp_b     = bind_tensor(p + "ffn_gate_inp.bias", false);
            lw.ffn_exp_probs_b    = bind_tensor(p + "exp_probs_b.bias", false);
            lw.ffn_gate_up_exps   = bind_tensor(p + "ffn_gate_up_exps.weight", false);
            lw.ffn_gate_exps      = bind_tensor(p + "ffn_gate_exps.weight", lw.ffn_gate_up_exps == nullptr);
            lw.ffn_up_exps        = bind_tensor(p + "ffn_up_exps.weight", lw.ffn_gate_up_exps == nullptr);
            lw.ffn_down_exps      = bind_tensor(p + "ffn_down_exps.weight", true);
            lw.ffn_gate_shexp     = bind_tensor(p + "ffn_gate_shexp.weight", false);
            lw.ffn_up_shexp       = bind_tensor(p + "ffn_up_shexp.weight", false);
            lw.ffn_down_shexp     = bind_tensor(p + "ffn_down_shexp.weight", false);
            lw.ffn_gate_inp_shexp = bind_tensor(p + "ffn_gate_inp_shexp.weight", false);
            if (!exec->trunk_arch_.moe.enabled) {
                exec->trunk_arch_.moe.enabled       = true;
                exec->trunk_arch_.moe.n_expert      = lw.ffn_gate_inp->ne[1];
                exec->trunk_arch_.moe.n_expert_used = std::min<int64_t>(2, lw.ffn_gate_inp->ne[1]);
                exec->trunk_arch_.moe.n_ff_exp      = lw.ffn_down_exps ? lw.ffn_down_exps->ne[0] : 0;
            }
        } else {
            lw.ffn_gate   = bind_tensor(p + "ffn_gate.weight", false);
            lw.ffn_up     = bind_tensor(p + "ffn_up.weight", true);
            lw.ffn_up_b   = bind_tensor(p + "ffn_up.bias", false);
            lw.ffn_down   = bind_tensor(p + "ffn_down.weight", true);
            lw.ffn_down_b = bind_tensor(p + "ffn_down.bias", false);
        }
        if (!err_out.empty()) { return MtpStatus::InvalidArgument; }

        if (ml.block.wq->ne[1] == 2 * trunk_arch.n_head * hd_k) {
            ml.gated_q_proj = true;
        } else if (ml.block.wq->ne[1] != trunk_arch.n_head * hd_k) {
            err_out = "invalid shape for " + p + "attn_q.weight";
            return MtpStatus::InvalidArgument;
        }
        if (ml.block.wk->ne[1] != n_embd_k_gqa || ml.block.wv->ne[1] != n_embd_v_gqa) {
            err_out = "invalid K/V projection shape in MTP layer " + p;
            return MtpStatus::InvalidArgument;
        }

        if (layout == MtpLayoutKind::Qwen4HyperConn) {
            const bool has_hc_attn = lw.hc_attn_norm && lw.hc_attn_up && (lw.hc_attn_down_inj || lw.hc_attn_down);
            const bool has_hc_ffn  = lw.hc_ffn_norm && lw.hc_ffn_up && (lw.hc_ffn_down_inj || lw.hc_ffn_down);
            if (!has_hc_attn && !lw.attn_norm) {
                err_out = "Qwen4HyperConn MTP missing hc_attn_* and fallback attn_norm in " + p;
                return MtpStatus::InvalidArgument;
            }
            if (!has_hc_ffn && !lw.ffn_norm) {
                err_out = "Qwen4HyperConn MTP missing hc_ffn_* and fallback ffn_norm in " + p;
                return MtpStatus::InvalidArgument;
            }
        }

        // Allocate dedicated MTP-owned KV slabs from ZwaanBufferPool (never touches trunk KV).
        const size_t k_bytes = static_cast<size_t>(n_embd_k_gqa) * static_cast<size_t>(total_kv_rows) * sizeof(float);
        const size_t v_bytes = static_cast<size_t>(n_embd_v_gqa) * static_cast<size_t>(total_kv_rows) * sizeof(float);
        std::string aerr;
        BufferHandle kh = pool.acquire(BufferClass::ContextMutableHost, exec->cpu_buft_, k_bytes, exec->cpu_be_, true, &aerr);
        if (!kh.valid()) {
            err_out = aerr.empty() ? "failed to acquire MTP K slab from pool" : aerr;
            return MtpStatus::OutOfMemory;
        }
        exec->kv_handles_.push_back(kh);
        BufferHandle vh = pool.acquire(BufferClass::ContextMutableHost, exec->cpu_buft_, v_bytes, exec->cpu_be_, true, &aerr);
        if (!vh.valid()) {
            err_out = aerr.empty() ? "failed to acquire MTP V slab from pool" : aerr;
            return MtpStatus::OutOfMemory;
        }
        exec->kv_handles_.push_back(vh);
        std::memset(kh.base, 0, k_bytes);
        std::memset(vh.base, 0, v_bytes);

        ml.k_slab = ggml_new_tensor_2d(exec->meta_ctx_, GGML_TYPE_F32, n_embd_k_gqa, total_kv_rows);
        ml.v_slab = ggml_new_tensor_2d(exec->meta_ctx_, GGML_TYPE_F32, n_embd_v_gqa, total_kv_rows);
        ml.k_slab->buffer = kh.buffer;
        ml.k_slab->data   = kh.base;
        ml.v_slab->buffer = vh.buffer;
        ml.v_slab->data   = vh.base;
    }

    exec->seq_pos_max_.assign(
        static_cast<size_t>(cfg.n_seq_max),
        std::vector<int32_t>(static_cast<size_t>(n_nextn), -1));

    out = std::move(exec);
    return MtpStatus::Ok;
}

MtpStatus NativeMtpExecutor::draft_step(
        int32_t         seq_id,
        int32_t         offset,
        const int32_t * tokens,
        const int32_t * positions,
        int32_t         n_tokens,
        const float *   inp_h,
        int32_t         h_dim,
        float *         out_logits,
        size_t          out_logits_len,
        float *         out_h_next,
        size_t          out_h_next_len,
        std::string &   err_out) {
    err_out.clear();
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max) {
        err_out = "MTP seq_id out of range";
        return MtpStatus::InvalidArgument;
    }
    if (offset < 0 || offset >= info_.n_nextn_layers) {
        err_out = "MTP layer offset out of range";
        return MtpStatus::InvalidArgument;
    }
    if (!tokens || !positions || !inp_h || n_tokens <= 0) {
        err_out = "MTP draft_step received null pointer or non-positive n_tokens";
        return MtpStatus::InvalidArgument;
    }
    const int32_t expected_h_dim = (info_.layout_kind == MtpLayoutKind::Qwen4HyperConn)
        ? (info_.n_embd * info_.hc_count)
        : info_.n_embd;
    if (h_dim != expected_h_dim) {
        err_out = "MTP h_dim mismatch: got " + std::to_string(h_dim) +
                  ", expected " + std::to_string(expected_h_dim);
        return MtpStatus::InvalidArgument;
    }
    if (out_logits && out_logits_len < static_cast<size_t>(n_tokens) * static_cast<size_t>(info_.n_vocab)) {
        err_out = "MTP out_logits buffer too small";
        return MtpStatus::InvalidArgument;
    }
    if (out_h_next && out_h_next_len < static_cast<size_t>(n_tokens) * static_cast<size_t>(expected_h_dim)) {
        err_out = "MTP out_h_next buffer too small";
        return MtpStatus::InvalidArgument;
    }
    int32_t max_pos = -1;
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= info_.n_vocab) {
            err_out = "MTP token ID out of vocab range";
            return MtpStatus::InvalidArgument;
        }
        if (positions[i] < 0 || positions[i] >= cfg_.n_ctx) {
            err_out = "MTP position out of n_ctx bounds";
            return MtpStatus::InvalidArgument;
        }
        max_pos = std::max(max_pos, positions[i]);
    }
    if (!all_finite(inp_h, static_cast<size_t>(n_tokens) * static_cast<size_t>(expected_h_dim))) {
        err_out = "MTP inp_h contains non-finite values";
        return MtpStatus::InvalidArgument;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto & ml = layers_[static_cast<size_t>(offset)];
    const int32_t prev_pm = seq_pos_max_[static_cast<size_t>(seq_id)][static_cast<size_t>(offset)];
    const int32_t n_kv = std::max(prev_pm, max_pos) + 1;
    const size_t scratch_req = std::max(base_scratch_bytes_, estimate_scratch_bytes(info_, n_tokens, n_kv));

    if (cfg_.max_mtp_ram_bytes > 0 && info_.kv_bytes + scratch_req > cfg_.max_mtp_ram_bytes) {
        err_out = "MTP step scratch exceeds max_mtp_ram_bytes";
        return MtpStatus::AdmissionRejected;
    }

    std::string aerr;
    BufferHandle sh = pool_->acquire(BufferClass::TempExecHost, cpu_buft_, scratch_req, cpu_be_, true, &aerr);
    if (!sh.valid()) {
        err_out = aerr.empty() ? "failed to acquire MTP scratch buffer from ZwaanBufferPool" : aerr;
        return MtpStatus::OutOfMemory;
    }
    info_.scratch_pool_bytes = std::max(info_.scratch_pool_bytes, static_cast<uint64_t>(sh.capacity));
    info_.mtp_ram_bytes      = info_.kv_bytes + info_.scratch_pool_bytes;

    struct ScratchGuard {
        ZwaanBufferPool * p;
        BufferHandle      h;
        ~ScratchGuard() { if (p && h.valid()) { p->release(h); } }
    } sguard{pool_, sh};

    ggml_context * ctx = ggml_init({sh.capacity, sh.base, /*no_alloc=*/false});
    if (!ctx) {
        err_out = "ggml_init failed on MTP scratch buffer";
        return MtpStatus::InternalError;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    ggml_tensor * inp_tok     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    const int32_t n_pos_plane = (trunk_arch_.rope_mode == RopeMode::Imrope) ? 4 : 1;
    ggml_tensor * inp_pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(n_tokens) * n_pos_plane);
    ggml_tensor * inp_kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_tensor * inp_mask    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tokens);
    ggml_tensor * inp_ht      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, expected_h_dim, n_tokens);

    std::memcpy(inp_tok->data, tokens, static_cast<size_t>(n_tokens) * sizeof(int32_t));
    int32_t * pp = static_cast<int32_t *>(inp_pos->data);
    if (n_pos_plane == 4) {
        std::memcpy(pp + static_cast<size_t>(n_tokens) * 0, positions, static_cast<size_t>(n_tokens) * sizeof(int32_t));
        std::memcpy(pp + static_cast<size_t>(n_tokens) * 1, positions, static_cast<size_t>(n_tokens) * sizeof(int32_t));
        std::memcpy(pp + static_cast<size_t>(n_tokens) * 2, positions, static_cast<size_t>(n_tokens) * sizeof(int32_t));
        std::memset(pp + static_cast<size_t>(n_tokens) * 3, 0, static_cast<size_t>(n_tokens) * sizeof(int32_t));
    } else {
        std::memcpy(pp, positions, static_cast<size_t>(n_tokens) * sizeof(int32_t));
    }
    int64_t * kp = static_cast<int64_t *>(inp_kv_idxs->data);
    const int64_t seq_base = static_cast<int64_t>(seq_id) * static_cast<int64_t>(cfg_.n_ctx);
    for (int32_t i = 0; i < n_tokens; ++i) {
        kp[i] = seq_base + static_cast<int64_t>(positions[i]);
    }
    float * mp = static_cast<float *>(inp_mask->data);
    for (int32_t r = 0; r < n_tokens; ++r) {
        const int32_t pr = positions[r];
        for (int32_t c = 0; c < n_kv; ++c) {
            mp[static_cast<size_t>(r) * static_cast<size_t>(n_kv) + static_cast<size_t>(c)] =
                (c <= pr) ? 0.0f : -INFINITY;
        }
    }
    std::memcpy(inp_ht->data, inp_h, static_cast<size_t>(n_tokens) * static_cast<size_t>(expected_h_dim) * sizeof(float));

    const float eps = trunk_arch_.norm_eps > 0.0f ? trunk_arch_.norm_eps : 1e-6f;
    ggml_tensor * tok_emb = ggml_get_rows(ctx, ml.embed_tokens, inp_tok);
    if (trunk_arch_.embd_scale != 1.0f && trunk_arch_.embd_scale > 0.0f) {
        tok_emb = ggml_scale(ctx, tok_emb, trunk_arch_.embd_scale);
    }

    ggml_tensor * h_next_t = nullptr;
    ggml_tensor * head_in  = nullptr;

    if (info_.layout_kind == MtpLayoutKind::Qwen4HyperConn) {
        const int64_t hc = info_.hc_count;
        const int64_t ne = info_.n_embd;
        ggml_tensor * en = ops::build_norm(ctx, tok_emb, ml.enorm, nullptr, NormKind::RmsNorm, eps);
        ggml_tensor * en3 = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, en, ne, 1, n_tokens), ne, hc, n_tokens, 1);
        ggml_tensor * hn_w = ggml_reshape_2d(ctx, ml.hnorm, ne, hc);
        ggml_tensor * h3 = ggml_reshape_3d(ctx, inp_ht, ne, hc, n_tokens);
        ggml_tensor * hn = ggml_mul(ctx, ggml_rms_norm(ctx, h3, eps), hn_w);
        ggml_tensor * eh = ggml_mul_mat(ctx, ml.eh_proj, ggml_concat(ctx, en3, hn, 0)); // [ne, hc, nt]
        ggml_tensor * res_hc = eh;

        const bool use_hc_attn = ml.block.hc_attn_norm && ml.block.hc_attn_up &&
                                 (ml.block.hc_attn_down_inj || ml.block.hc_attn_down);
        ggml_tensor * attn_inj = nullptr;
        ggml_tensor * cur = nullptr;
        if (use_hc_attn) {
            auto amix = hybrid::build_hc_mix(
                ctx, res_hc, ml.block.hc_attn_norm, ml.block.hc_attn_down, ml.block.hc_attn_up,
                ml.block.hc_attn_inject, ml.block.hc_attn_down_inj, ne, hc, eps, ml.layer_idx);
            cur = amix.mixed;
            attn_inj = amix.inject;
        } else {
            ggml_tensor * mean = ggml_cont(ctx, ggml_view_2d(ctx, res_hc, ne, n_tokens,
                                                             ggml_row_size(res_hc->type, ne) * hc, 0));
            for (int64_t c = 1; c < hc; ++c) {
                mean = ggml_add(ctx, mean, ggml_view_2d(ctx, res_hc, ne, n_tokens,
                                                        ggml_row_size(res_hc->type, ne) * hc,
                                                        ggml_row_size(res_hc->type, ne) * c));
            }
            cur = ops::build_norm(ctx, ggml_scale(ctx, mean, 1.0f / static_cast<float>(hc)),
                                  ml.block.attn_norm, ml.block.attn_norm_b, NormKind::RmsNorm, eps);
        }
        cur = build_mtp_gqa_attn(
            ctx, gf, cur, ml.block, trunk_arch_, inp_pos, inp_kv_idxs, inp_mask,
            ml.k_slab, ml.v_slab, seq_id, cfg_.n_ctx, n_kv, hd_k_, hd_v_,
            ml.gated_q_proj, n_tokens, ml.layer_idx);
        if (use_hc_attn) {
            res_hc = hybrid::build_hc_combine(ctx, res_hc, cur, attn_inj, ne, hc, ml.layer_idx);
        } else {
            res_hc = ggml_add(ctx, res_hc, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, cur, ne, 1, n_tokens), ne, hc, n_tokens, 1));
        }

        const bool use_hc_ffn = ml.block.hc_ffn_norm && ml.block.hc_ffn_up &&
                                (ml.block.hc_ffn_down_inj || ml.block.hc_ffn_down);
        ggml_tensor * ffn_inj = nullptr;
        ggml_tensor * ffn_in  = nullptr;
        if (use_hc_ffn) {
            auto fmix = hybrid::build_hc_mix(
                ctx, res_hc, ml.block.hc_ffn_norm, ml.block.hc_ffn_down, ml.block.hc_ffn_up,
                ml.block.hc_ffn_inject, ml.block.hc_ffn_down_inj, ne, hc, eps, ml.layer_idx);
            ffn_in  = fmix.mixed;
            ffn_inj = fmix.inject;
        } else {
            ggml_tensor * mean = ggml_cont(ctx, ggml_view_2d(ctx, res_hc, ne, n_tokens,
                                                             ggml_row_size(res_hc->type, ne) * hc, 0));
            for (int64_t c = 1; c < hc; ++c) {
                mean = ggml_add(ctx, mean, ggml_view_2d(ctx, res_hc, ne, n_tokens,
                                                        ggml_row_size(res_hc->type, ne) * hc,
                                                        ggml_row_size(res_hc->type, ne) * c));
            }
            ffn_in = ops::build_norm(ctx, ggml_scale(ctx, mean, 1.0f / static_cast<float>(hc)),
                                     ml.block.ffn_norm, ml.block.ffn_norm_b, NormKind::RmsNorm, eps);
        }
        ggml_tensor * fout = (ml.block.ffn_gate_inp != nullptr)
            ? ops::build_moe_ffn(ctx, gf, ffn_in, ml.block, trunk_arch_.moe, trunk_arch_.ffn_act, ml.layer_idx)
            : ops::build_dense_ffn(ctx, ffn_in, ml.block.ffn_gate, nullptr, ml.block.ffn_up, ml.block.ffn_up_b,
                                   ml.block.ffn_down, ml.block.ffn_down_b, trunk_arch_.ffn_act, ml.layer_idx);
        if (use_hc_ffn) {
            res_hc = hybrid::build_hc_combine(ctx, res_hc, fout, ffn_inj, ne, hc, ml.layer_idx);
        } else {
            res_hc = ggml_add(ctx, res_hc, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, fout, ne, 1, n_tokens), ne, hc, n_tokens, 1));
        }

        h_next_t = ggml_reshape_2d(ctx, res_hc, ne * hc, n_tokens);
        head_in  = hybrid::build_hc_mix(
            ctx, res_hc, ml.hc_head_norm, ml.hc_head_down, ml.hc_head_up,
            nullptr, nullptr, ne, hc, eps, -1).mixed;
    } else {
        ggml_tensor * en = ops::build_norm(ctx, tok_emb, ml.enorm, nullptr, NormKind::RmsNorm, eps);
        ggml_tensor * hn = ops::build_norm(ctx, inp_ht, ml.hnorm, nullptr, NormKind::RmsNorm, eps);
        ggml_tensor * inpL = ggml_mul_mat(ctx, ml.eh_proj, ggml_concat(ctx, en, hn, 0));

        ggml_tensor * cur = ml.block.attn_norm
            ? ops::build_norm(ctx, inpL, ml.block.attn_norm, ml.block.attn_norm_b, NormKind::RmsNorm, eps)
            : inpL;
        cur = build_mtp_gqa_attn(
            ctx, gf, cur, ml.block, trunk_arch_, inp_pos, inp_kv_idxs, inp_mask,
            ml.k_slab, ml.v_slab, seq_id, cfg_.n_ctx, n_kv, hd_k_, hd_v_,
            ml.gated_q_proj, n_tokens, ml.layer_idx);
        ggml_tensor * ffn_res = ggml_add(ctx, inpL, cur);
        ggml_tensor * ffn_in = ml.block.ffn_norm
            ? ops::build_norm(ctx, ffn_res, ml.block.ffn_norm, ml.block.ffn_norm_b, NormKind::RmsNorm, eps)
            : ffn_res;
        ggml_tensor * fout = (ml.block.ffn_gate_inp != nullptr)
            ? ops::build_moe_ffn(ctx, gf, ffn_in, ml.block, trunk_arch_.moe, trunk_arch_.ffn_act, ml.layer_idx)
            : ops::build_dense_ffn(ctx, ffn_in, ml.block.ffn_gate, nullptr, ml.block.ffn_up, ml.block.ffn_up_b,
                                   ml.block.ffn_down, ml.block.ffn_down_b, trunk_arch_.ffn_act, ml.layer_idx);
        ggml_tensor * out_h = ggml_add(ctx, ffn_res, fout);
        if (ml.layer_out_norm) {
            out_h = ops::build_norm(ctx, out_h, ml.layer_out_norm, nullptr, NormKind::RmsNorm, eps);
        }
        h_next_t = out_h;
        head_in  = ml.shared_head_norm
            ? ops::build_norm(ctx, out_h, ml.shared_head_norm, nullptr, NormKind::RmsNorm, eps)
            : out_h;
    }

    ggml_tensor * logits_t = nullptr;
    if (out_logits) {
        logits_t = ggml_mul_mat(ctx, ml.shared_head_head, head_in);
        if (trunk_arch_.logit_scale != 1.0f) {
            logits_t = ggml_scale(ctx, logits_t, trunk_arch_.logit_scale);
        }
        if (trunk_arch_.final_logit_softcap > 0.0f) {
            logits_t = ops::build_softcap(ctx, logits_t, trunk_arch_.final_logit_softcap);
        }
        ggml_set_output(logits_t);
        ggml_build_forward_expand(gf, logits_t);
    }
    if (out_h_next) {
        ggml_set_output(h_next_t);
        ggml_build_forward_expand(gf, h_next_t);
    }
    if (!out_logits && !out_h_next) {
        ggml_build_forward_expand(gf, h_next_t);
    }

    const ggml_status cst = ggml_backend_graph_compute(cpu_be_, gf);
    if (cst != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        err_out = "MTP graph compute failed with status " + std::to_string(static_cast<int>(cst));
        return MtpStatus::InternalError;
    }

    bool finite_ok = true;
    if (out_logits) {
        const size_t n_el = static_cast<size_t>(n_tokens) * static_cast<size_t>(info_.n_vocab);
        std::memcpy(out_logits, logits_t->data, n_el * sizeof(float));
        finite_ok = finite_ok && all_finite(out_logits, n_el);
    }
    if (out_h_next) {
        const size_t n_el = static_cast<size_t>(n_tokens) * static_cast<size_t>(expected_h_dim);
        std::memcpy(out_h_next, h_next_t->data, n_el * sizeof(float));
        finite_ok = finite_ok && all_finite(out_h_next, n_el);
    }
    ggml_free(ctx);
    if (!finite_ok) {
        err_out = "MTP step produced non-finite output";
        return MtpStatus::InternalError;
    }

    seq_pos_max_[static_cast<size_t>(seq_id)][static_cast<size_t>(offset)] = std::max(prev_pm, max_pos);
    info_.last_draft_us = elapsed_us_mtp(t0, std::chrono::steady_clock::now());
    return MtpStatus::Ok;
}

MtpStatus NativeMtpExecutor::draft_chain(
        int32_t                seq_id,
        int32_t                start_tok,
        int32_t                cur_pos,
        const float *          inp_h,
        int32_t                h_dim,
        int32_t                max_k,
        std::vector<int32_t> & out_tokens,
        std::string &          err_out) {
    out_tokens.clear();
    err_out.clear();
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max || !inp_h || max_k <= 0) {
        err_out = "invalid draft_chain arguments";
        return MtpStatus::InvalidArgument;
    }
    const int32_t expected_h_dim = (info_.layout_kind == MtpLayoutKind::Qwen4HyperConn)
        ? (info_.n_embd * info_.hc_count)
        : info_.n_embd;
    if (expected_h_dim <= 0 || h_dim != expected_h_dim) {
        err_out = "draft_chain h_dim mismatch: got " + std::to_string(h_dim) +
                  ", expected " + std::to_string(expected_h_dim);
        return MtpStatus::InvalidArgument;
    }
    const int32_t k = std::min(max_k, info_.n_nextn_layers);
    if (cur_pos < 0 || cur_pos + k > cfg_.n_ctx) {
        err_out = "draft_chain position exceeds n_ctx";
        return MtpStatus::InvalidArgument;
    }
    const auto saved_pm = seq_pos_max_[static_cast<size_t>(seq_id)];
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> logits(static_cast<size_t>(info_.n_vocab), 0.0f);
    std::vector<float> h_cur(inp_h, inp_h + static_cast<size_t>(h_dim));
    std::vector<float> h_next(static_cast<size_t>(h_dim), 0.0f);
    int32_t cur_tok = start_tok;

    out_tokens.reserve(static_cast<size_t>(k));
    for (int32_t off = 0; off < k; ++off) {
        const int32_t pos = cur_pos + off;
        const MtpStatus st = draft_step(
            seq_id, off, &cur_tok, &pos, 1,
            h_cur.data(), h_dim,
            logits.data(), logits.size(),
            (off + 1 < k) ? h_next.data() : nullptr,
            (off + 1 < k) ? h_next.size() : 0,
            err_out);
        if (st != MtpStatus::Ok) {
            seq_pos_max_[static_cast<size_t>(seq_id)] = saved_pm;
            out_tokens.clear();
            return st;
        }
        const int32_t pred = argmax_f32_mtp(logits.data(), info_.n_vocab);
        out_tokens.push_back(pred);
        cur_tok = pred;
        if (off + 1 < k) { h_cur.swap(h_next); }
    }
    info_.last_draft_us = elapsed_us_mtp(t0, std::chrono::steady_clock::now());
    return MtpStatus::Ok;
}

MtpStatus NativeMtpExecutor::rollback_seq(int32_t seq_id, int32_t n_past) {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max || n_past < 0) {
        return MtpStatus::InvalidArgument;
    }
    const int32_t new_max = n_past - 1;
    for (int32_t & pm : seq_pos_max_[static_cast<size_t>(seq_id)]) {
        if (pm > new_max) { pm = new_max; }
    }
    return MtpStatus::Ok;
}

void NativeMtpExecutor::reset_seq(int32_t seq_id) {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max) { return; }
    auto & row = seq_pos_max_[static_cast<size_t>(seq_id)];
    std::fill(row.begin(), row.end(), -1);
}

int32_t NativeMtpExecutor::seq_pos_max(int32_t seq_id) const {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max) { return -1; }
    int32_t mx = -1;
    for (int32_t pm : seq_pos_max_[static_cast<size_t>(seq_id)]) {
        mx = std::max(mx, pm);
    }
    return mx;
}

} // namespace zwaan::native::spec
