// Zwaan Modular Hybrid MoE Split-Tier Decode Executor (Z6.5).
//
// Zero llama.cpp dependencies (pure libggml + existing hybrid/qsa/ops primitives).
// Supports Qwen4Exp-style hybrid MoE split-tier decode:
//   - Gated DeltaNet recurrent layers + QSA sparse attention layers + HyperConn
//   - Layer-1 storage-backed PLE lookup overlapped with Layer-0 compute
//   - Split-tier ExpertCache hit/miss MoE decode (CPU_REPACK Q4_K coexistence)

#include "zwaan_arch_ops.h"
#include "zwaan_backend.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_moe_split_hybrid.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>

namespace zwaan::native {

namespace {

inline uint64_t now_us_hyb() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline bool checked_mul_u64_h(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

inline size_t align_up_sz_h(size_t v, size_t a) {
    if (a <= 1) { return v; }
    const size_t r = v % a;
    return r == 0 ? v : (v + (a - r));
}

} // namespace

HybridSplitPlan validate_hybrid_split_plan_caps(
        const ModelArchDesc &             arch,
        const std::vector<LayerWeights> & layers,
        bool                              has_tok_embd,
        bool                              has_output,
        bool                              has_output_norm,
        bool                              has_hc_head,
        const TensorDesc *                ple_tensor_desc,
        std::string *                     err_out) {
    HybridSplitPlan p{};
    auto fail = [&](const std::string & msg) {
        p.supported = false;
        p.reason = msg;
        if (err_out) { *err_out = msg; }
        return p;
    };

    if (!is_hybrid_arch(arch.kind) || !arch.moe.enabled) {
        return fail("hybrid split executor requires a hybrid MoE architecture");
    }
    if (arch.n_layers <= 0 || arch.n_embd <= 0 || arch.moe.n_expert_used <= 0 ||
        arch.moe.n_expert_used > 32 || static_cast<int64_t>(layers.size()) < arch.n_layers) {
        return fail("hybrid split executor invalid layer/embd/n_expert_used dimensions");
    }
    if (arch.any_swa_layer) {
        return fail("hybrid split executor does not yet support SWA layers");
    }
    if (!has_output || !has_tok_embd) {
        return fail("hybrid split executor missing tok_embd or output tensor");
    }
    if (arch.hc.enabled && (arch.hc.count <= 0 || !has_hc_head)) {
        return fail("hybrid split executor missing HyperConn head tensors");
    }
    if (!arch.hc.enabled && !has_output_norm) {
        return fail("hybrid split executor missing output_norm tensor");
    }

    p.n_layers = static_cast<int32_t>(arch.n_layers);
    p.n_expert_used = static_cast<int32_t>(arch.moe.n_expert_used);
    p.has_hyperconn = arch.hc.enabled;
    p.hc_count = arch.hc.count;
    p.has_ple_ngram = arch.ple_ngram.enabled;

    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = layers[static_cast<size_t>(il)];
        if (arch.is_recurrent_at(il)) {
            ++p.n_recurrent_layers;
        } else if (arch.indexer.enabled && lw.indexer_q_proj != nullptr) {
            ++p.n_qsa_layers;
        } else {
            ++p.n_full_attn_layers;
        }
        if (arch.is_ple_at(il)) {
            if (p.ple_layer_idx >= 0) {
                return fail("hybrid split executor currently supports one PLE-ngram injection layer");
            }
            if (!lw.ple_key || !lw.ple_value || !lw.ple_norm_key ||
                !lw.ple_norm_query || !lw.ple_norm_conv || !lw.ple_conv1d) {
                return fail("hybrid split executor missing PLE conv tensors");
            }
            p.ple_layer_idx = static_cast<int32_t>(il);
        }
        const bool hc_attn_ok = lw.hc_attn_norm && lw.hc_attn_up &&
            (lw.hc_attn_down_inj || (lw.hc_attn_down && lw.hc_attn_inject));
        const bool hc_ffn_ok = lw.hc_ffn_norm && lw.hc_ffn_up &&
            (lw.hc_ffn_down_inj || (lw.hc_ffn_down && lw.hc_ffn_inject));
        if (arch.hc.enabled && (!hc_attn_ok || !hc_ffn_ok)) {
            return fail("hybrid split executor missing HyperConn layer tensors");
        }
        const bool is_moe = (lw.ffn_gate_inp != nullptr);
        const bool is_dense = (!is_moe && lw.ffn_gate && lw.ffn_up && lw.ffn_down);
        if (!is_dense && (!is_moe || !lw.ffn_down_exps ||
            (!lw.ffn_gate_up_exps && (!lw.ffn_gate_exps || !lw.ffn_up_exps)))) {
            return fail("hybrid split executor requires dense FFN or MoE router + routed expert tensors");
        }
    }

    if (p.has_ple_ngram) {
        if (p.ple_layer_idx < 0 || arch.ple_ngram.n_heads <= 0 || arch.ple_ngram.head_dim <= 0) {
            return fail("hybrid split executor invalid PLE-ngram metadata");
        }
        if (!ple_tensor_desc || ple_tensor_desc->ne[1] <= 0 || ple_tensor_desc->nbytes == 0 ||
            (ple_tensor_desc->nbytes % static_cast<uint64_t>(ple_tensor_desc->ne[1])) != 0) {
            return fail("hybrid split executor missing or malformed per_layer_token_embd.weight descriptor");
        }
        p.ple_row_bytes = ple_tensor_desc->nbytes / static_cast<uint64_t>(ple_tensor_desc->ne[1]);
        p.ple_rows_per_token = static_cast<uint64_t>(arch.ple_ngram.n_heads);
        if (!checked_mul_u64_h(p.ple_row_bytes, p.ple_rows_per_token, p.ple_compact_bytes)) {
            return fail("hybrid split executor PLE compact byte size overflow");
        }
    }

    p.supported = true;
    p.reason = "supported";
    return p;
}

HybridSplitPlan validate_hybrid_split_support(
        const NativeWeightModel & model,
        std::string *             err_out) {
    const bool has_hc_head = model.hc_head_norm() && model.hc_head_down() && model.hc_head_up();
    return validate_hybrid_split_plan_caps(
        model.arch(), model.layers(),
        model.tok_embd() != nullptr, model.output() != nullptr, model.output_norm() != nullptr,
        has_hc_head, model.gguf().find_tensor("per_layer_token_embd.weight"), err_out);
}

uint64_t MoESplitHybridExecutor::estimate_vram_bytes(
        const NativeWeightModel & model,
        int32_t                   max_mask_nkv,
        bool                      use_flash_attn) {
    const auto & arch = model.arch();
    const uint64_t n_embd = static_cast<uint64_t>(std::max<int64_t>(1, arch.n_embd));
    const uint64_t hc = static_cast<uint64_t>(arch.hc.enabled ? std::max<int64_t>(1, arch.hc.count) : 1);
    const uint64_t n_vocab = static_cast<uint64_t>(std::max<int64_t>(1, arch.n_vocab));
    const uint64_t n_used = static_cast<uint64_t>(std::max<int64_t>(1, arch.moe.n_expert_used));
    const uint64_t gm = static_cast<uint64_t>(std::max<int32_t>(256, max_mask_nkv));
    const uint64_t mask_eb = use_flash_attn ? 2ULL : 4ULL;
    const uint64_t io = align_up_sz_h(static_cast<size_t>(n_embd * hc * 4), 256) * 2ULL
                      + align_up_sz_h(static_cast<size_t>(n_embd * 4), 256) * 5ULL
                      + align_up_sz_h(static_cast<size_t>(n_vocab * 4), 256)
                      + align_up_sz_h(static_cast<size_t>(gm * mask_eb), 256)
                      + align_up_sz_h(static_cast<size_t>(n_used * 8), 256) * 6ULL
                      + (1ULL << 20);
    const uint64_t pre_ws = n_embd * hc * 32ULL + gm * 16ULL + (16ULL << 20);
    const uint64_t static_ws = n_vocab * 8ULL + n_embd * n_used * 16ULL + (8ULL << 20);
    return align_up_sz_h(static_cast<size_t>(io + pre_ws + static_ws), 4096);
}

void MoESplitHybridExecutor::free_staging() {
    free_batch_scratch();
    if (pre_moe_galloc_)    { ggml_gallocr_free(pre_moe_galloc_);    pre_moe_galloc_ = nullptr; }
    if (static_gpu_galloc_) { ggml_gallocr_free(static_gpu_galloc_); static_gpu_galloc_ = nullptr; }
    if (cpu_galloc_)        { ggml_gallocr_free(cpu_galloc_);        cpu_galloc_ = nullptr; }
    pre_moe_buf_size_ = 0;
    static_gpu_buf_size_ = 0;
    pre_moe_graphs_prebound_ = false;
    static_graphs_prebound_ = false;
    cpu_graphs_prebound_ = false;
    if (io_ctx_) { ggml_free(io_ctx_); io_ctx_ = nullptr; }
    if (io_buf_) { ggml_backend_buffer_free(io_buf_); io_buf_ = nullptr; }
    io_hc_state_ = io_ffn_inject_ = io_ple_raw_ = io_d2h_pkt_ = io_moe_in_ = io_topk_ = io_weights_ = nullptr;
    io_mlp_out_ = io_hit_sum_ = io_miss_sum_ = io_pos_ = io_kv_idx_ = io_rs_read_ = io_rs_write_ = io_mask_ = nullptr;
    io_qsa_pool_cells_ = io_qsa_pool_idxs_ = io_qsa_pool_mask_ = io_qsa_tail_idxs_ = nullptr;
    io_qsa_new_idxs_ = io_qsa_new_rep_ = io_qsa_new_pos_ = nullptr;
    io_logits_ = io_argmax_ = io_logits_sum_ = nullptr;
    io_hit_pkt_.clear(); hit_pkt_bytes_.clear(); io_hit_slots_.clear(); io_hit_weights_.clear();
    last_mask_shadow_.clear();
    d2h_pkt_bytes_ = 0; hit_slots_stride_b_ = 0;
    if (cpu_io_ctx_) { ggml_free(cpu_io_ctx_); cpu_io_ctx_ = nullptr; }
    if (cpu_io_buf_) { ggml_backend_buffer_free(cpu_io_buf_); cpu_io_buf_ = nullptr; }
    if (cpu_pin_alias_buf_) { ggml_backend_buffer_free(cpu_pin_alias_buf_); cpu_pin_alias_buf_ = nullptr; }
    c_moe_in_ = c_miss_sum_ = nullptr;
    c_miss_ids_.clear(); c_miss_weights_.clear();
    if (pin_buf_) { ggml_backend_buffer_free(pin_buf_); pin_buf_ = nullptr; }
    pin_base_ = nullptr;
    pin_fallback_.clear(); pin_fallback_.shrink_to_fit();
    h_hc_init_ = h_moe_in_ = h_weights_ = h_hit_weights_ = h_miss_sum_ = h_logits_sum_ = nullptr;
    h_d2h_pkt_ = h_hit_pkt_ = nullptr;
    h_topk_ = h_hit_slots_ = h_pos_ = h_rs_read_ = h_argmax_ = nullptr;
    h_kv_idx_ = h_rs_write_ = nullptr;
    ple_raw_host_.clear(); ple_raw_host_.shrink_to_fit();
    ple_f32_host_.clear(); ple_f32_host_.shrink_to_fit();
    ple_rows_scratch_.clear(); ple_rows_scratch_.shrink_to_fit();
}

bool MoESplitHybridExecutor::has_buffers() const {
    return io_buf_ != nullptr || pre_moe_galloc_ != nullptr ||
           static_gpu_galloc_ != nullptr || cpu_galloc_ != nullptr ||
           cpu_io_buf_ != nullptr || cpu_pin_alias_buf_ != nullptr || pin_buf_ != nullptr ||
           pre_0_.ctx != nullptr || !post_pre_.empty();
}

bool MoESplitHybridExecutor::allocate_staging(std::string * err_out) {
    free_staging();
    const auto & arch = model_->arch();
    const int32_t n_used = plan_.n_expert_used;
    if (plan_.ple_compact_bytes > 0) {
        ple_raw_host_.assign(static_cast<size_t>(plan_.ple_compact_bytes), 0);
        ple_f32_host_.assign(static_cast<size_t>(arch.ple_ngram.head_dim) * static_cast<size_t>(arch.ple_ngram.n_heads), 0.0f);
        ple_rows_scratch_.assign(static_cast<size_t>(plan_.ple_rows_per_token), 0);
    }
    if (!gpu_dev_) {
        return true;
    }
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    if (!gpu_buft) {
        if (err_out) { *err_out = "null GPU buffer type for hybrid split staging"; }
        return false;
    }
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(gpu_buft), 256u);
    const size_t io_meta = ggml_tensor_overhead() * static_cast<size_t>(64 + 3 * n_used) + 4096;
    io_ctx_ = ggml_init({io_meta, nullptr, true});
    if (!io_ctx_) {
        if (err_out) { *err_out = "failed allocating hybrid split IO ggml_context"; }
        return false;
    }

    const size_t d2h_embd_b = align_up_sz_h(static_cast<size_t>(n_embd_) * sizeof(float), align);
    const size_t d2h_k_b    = align_up_sz_h(static_cast<size_t>(n_used) * sizeof(int32_t), align);
    const size_t d2h_w_b    = static_cast<size_t>(n_used) * sizeof(float);
    d2h_pkt_bytes_ = d2h_embd_b + d2h_k_b + d2h_w_b;
    hit_slots_stride_b_ = align_up_sz_h(static_cast<size_t>(n_used) * sizeof(int32_t), align);

    io_hc_state_   = ggml_new_tensor_3d(io_ctx_, GGML_TYPE_F32, n_embd_, hc_, 1);
    io_ffn_inject_ = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, hc_, 1);
    io_d2h_pkt_    = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I8, static_cast<int64_t>(d2h_pkt_bytes_));
    io_moe_in_     = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_topk_       = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_I32, n_used, 1);
    io_weights_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_used, 1);
    io_mlp_out_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_hit_sum_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_miss_sum_   = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    const int32_t n_pos = (arch.rope_mode == RopeMode::Imrope) ? 4 : 1;
    io_pos_        = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, n_pos);
    io_kv_idx_     = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I64, 1);
    io_rs_read_    = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, 1);
    io_rs_write_   = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I64, 1);
    if (plan_.n_qsa_layers > 0 || plan_.n_full_attn_layers > 0) {
        io_mask_ = ggml_new_tensor_4d(io_ctx_, use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32, max_mask_nkv_, 1, 1, 1);
    }
    if (plan_.has_ple_ngram) {
        // Upload dequantized F32 rows (raw quantized bytes stay inside PleStorageTable cache);
        // ggml-cuda GGML_OP_CPY does not support IQ4_NL/Q5_K -> F32 directly.
        io_ple_raw_ = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, arch.ple_ngram.head_dim, arch.ple_ngram.n_heads);
    }
    if (qsa_active_ && qsa_kpool_ >= 2) {
        const ggml_type pm_type = (use_flash_attn_ && qsa_use_li_op_) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        io_qsa_pool_cells_ = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, qsa_max_n_pool_);
        io_qsa_pool_idxs_  = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_I32, qsa_kpool_, qsa_max_n_pool_);
        io_qsa_pool_mask_  = ggml_new_tensor_2d(io_ctx_, pm_type, qsa_max_n_pool_, 1);
        io_qsa_tail_idxs_  = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_I32, qsa_kpool_ - 1, 1);
        io_qsa_new_idxs_   = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_I32, qsa_kpool_, qsa_max_n_new_);
        io_qsa_new_rep_    = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I64, qsa_max_n_new_);
        io_qsa_new_pos_    = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, 4 * qsa_max_n_new_);
    }
    io_logits_     = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_vocab_, 1);
    io_argmax_     = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, 1);
    io_logits_sum_ = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_F32, 1);
    io_hit_pkt_.assign(static_cast<size_t>(n_used) + 1, nullptr);
    hit_pkt_bytes_.assign(static_cast<size_t>(n_used) + 1, 0);
    io_hit_slots_.assign(static_cast<size_t>(n_used) + 1, nullptr);
    io_hit_weights_.assign(static_cast<size_t>(n_used) + 1, nullptr);
    for (int32_t h = 1; h <= n_used; ++h) {
        const size_t hs = static_cast<size_t>(h);
        hit_pkt_bytes_[hs]  = hit_slots_stride_b_ + hs * sizeof(float);
        io_hit_pkt_[hs]     = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I8, static_cast<int64_t>(hit_pkt_bytes_[hs]));
        io_hit_slots_[hs]   = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_I32, h, 1);
        io_hit_weights_[hs] = ggml_new_tensor_3d(io_ctx_, GGML_TYPE_F32, 1, h, 1);
    }

    size_t io_cur = 0;
    auto plan_off = [&](ggml_tensor * t) -> size_t {
        if (!t) { return 0; }
        const size_t off = align_up_sz_h(io_cur, align);
        io_cur = off + static_cast<size_t>(ggml_backend_buft_get_alloc_size(gpu_buft, t));
        return off;
    };
    const size_t off_hc = plan_off(io_hc_state_), off_finj = plan_off(io_ffn_inject_);
    const size_t off_d2h = align_up_sz_h(io_cur, align);
    io_cur = off_d2h + align_up_sz_h(d2h_pkt_bytes_, align);
    const size_t off_mlp = plan_off(io_mlp_out_), off_hs = plan_off(io_hit_sum_), off_ms = plan_off(io_miss_sum_);
    const size_t off_pos = plan_off(io_pos_), off_kvi = plan_off(io_kv_idx_);
    const size_t off_rsr = plan_off(io_rs_read_), off_rsw = plan_off(io_rs_write_);
    const size_t off_mask = plan_off(io_mask_), off_ple = plan_off(io_ple_raw_);
    const size_t off_qpc = plan_off(io_qsa_pool_cells_), off_qpi = plan_off(io_qsa_pool_idxs_);
    const size_t off_qpm = plan_off(io_qsa_pool_mask_), off_qti = plan_off(io_qsa_tail_idxs_);
    const size_t off_qni = plan_off(io_qsa_new_idxs_), off_qnr = plan_off(io_qsa_new_rep_), off_qnp = plan_off(io_qsa_new_pos_);
    const size_t off_lg = plan_off(io_logits_), off_am = plan_off(io_argmax_), off_ls = plan_off(io_logits_sum_);
    std::vector<size_t> off_hp(static_cast<size_t>(n_used) + 1, 0);
    for (int32_t h = 1; h <= n_used; ++h) {
        const size_t hs = static_cast<size_t>(h);
        off_hp[hs] = align_up_sz_h(io_cur, align);
        io_cur = off_hp[hs] + align_up_sz_h(hit_pkt_bytes_[hs], align);
    }
    io_buf_ = ggml_backend_buft_alloc_buffer(gpu_buft, align_up_sz_h(io_cur, align));
    if (!io_buf_) {
        free_staging();
        if (err_out) { *err_out = "failed allocating hybrid split IO GPU buffer"; }
        return false;
    }
    ggml_backend_buffer_clear(io_buf_, 0);
    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(io_buf_));
    auto bind = [&](ggml_tensor * t, size_t off) -> bool {
        return !t || ggml_backend_tensor_alloc(io_buf_, t, base + off) == GGML_STATUS_SUCCESS;
    };
    bool ok = bind(io_hc_state_, off_hc) && bind(io_ffn_inject_, off_finj) &&
              bind(io_d2h_pkt_, off_d2h) && bind(io_moe_in_, off_d2h) &&
              bind(io_topk_, off_d2h + d2h_embd_b) && bind(io_weights_, off_d2h + d2h_embd_b + d2h_k_b) &&
              bind(io_mlp_out_, off_mlp) && bind(io_hit_sum_, off_hs) && bind(io_miss_sum_, off_ms) &&
              bind(io_pos_, off_pos) && bind(io_kv_idx_, off_kvi) &&
              bind(io_rs_read_, off_rsr) && bind(io_rs_write_, off_rsw) &&
              bind(io_mask_, off_mask) && bind(io_ple_raw_, off_ple) &&
              bind(io_qsa_pool_cells_, off_qpc) && bind(io_qsa_pool_idxs_, off_qpi) &&
              bind(io_qsa_pool_mask_, off_qpm) && bind(io_qsa_tail_idxs_, off_qti) &&
              bind(io_qsa_new_idxs_, off_qni) && bind(io_qsa_new_rep_, off_qnr) && bind(io_qsa_new_pos_, off_qnp) &&
              bind(io_logits_, off_lg) && bind(io_argmax_, off_am) && bind(io_logits_sum_, off_ls);
    for (int32_t h = 1; h <= n_used && ok; ++h) {
        const size_t hs = static_cast<size_t>(h);
        ok = bind(io_hit_pkt_[hs], off_hp[hs]) && bind(io_hit_slots_[hs], off_hp[hs]) &&
             bind(io_hit_weights_[hs], off_hp[hs] + hit_slots_stride_b_);
    }
    if (!ok) {
        free_staging();
        if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for hybrid split IO staging"; }
        return false;
    }

    const size_t hc_b = align_up_sz_h(static_cast<size_t>(n_embd_) * static_cast<size_t>(hc_) * sizeof(float), align);
    const size_t embd_b = align_up_sz_h(static_cast<size_t>(n_embd_) * sizeof(float), align);
    const size_t d2h_pb = align_up_sz_h(d2h_pkt_bytes_, align);
    const size_t hit_pb = align_up_sz_h(hit_slots_stride_b_ + static_cast<size_t>(n_used) * sizeof(float), align);
    const size_t pin_sz = align_up_sz_h(hc_b + embd_b + d2h_pb + hit_pb + 512, 4096);
    if (ggml_backend_buffer_type_t host_buft = zwaan_backend_host_buffer_type(gpu_dev_)) {
        pin_buf_ = ggml_backend_buft_alloc_buffer(host_buft, pin_sz);
        if (pin_buf_) { pin_base_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pin_buf_)); }
    }
    if (!pin_base_) { pin_fallback_.resize(pin_sz); pin_base_ = pin_fallback_.data(); }
    size_t po = 0;
    h_hc_init_     = reinterpret_cast<float *>(pin_base_ + po);   po += hc_b;
    h_miss_sum_    = reinterpret_cast<float *>(pin_base_ + po);   po += embd_b;
    h_d2h_pkt_     = pin_base_ + po;                              po += d2h_pb;
    h_moe_in_      = reinterpret_cast<float *>(h_d2h_pkt_);
    h_topk_        = reinterpret_cast<int32_t *>(h_d2h_pkt_ + d2h_embd_b);
    h_weights_     = reinterpret_cast<float *>(h_d2h_pkt_ + d2h_embd_b + d2h_k_b);
    h_hit_pkt_     = pin_base_ + po;                              po += hit_pb;
    h_hit_slots_   = reinterpret_cast<int32_t *>(h_hit_pkt_);
    h_hit_weights_ = reinterpret_cast<float *>(h_hit_pkt_ + hit_slots_stride_b_);
    h_pos_         = reinterpret_cast<int32_t *>(pin_base_ + po); po += 64;
    h_kv_idx_      = reinterpret_cast<int64_t *>(pin_base_ + po); po += 64;
    h_rs_read_     = reinterpret_cast<int32_t *>(pin_base_ + po); po += 64;
    h_rs_write_    = reinterpret_cast<int64_t *>(pin_base_ + po); po += 64;
    h_argmax_      = reinterpret_cast<int32_t *>(pin_base_ + po); po += 64;
    h_logits_sum_  = reinterpret_cast<float *>(pin_base_ + po);   po += 64;

    if (cache_ && cache_->active()) {
        cpu_io_ctx_ = ggml_init({ggml_tensor_overhead() * static_cast<size_t>(8 + 2 * n_used) + 1024, nullptr, true});
        if (!cpu_io_ctx_) { free_staging(); return false; }
        c_moe_in_   = ggml_new_tensor_2d(cpu_io_ctx_, GGML_TYPE_F32, n_embd_, 1);
        c_miss_sum_ = ggml_new_tensor_2d(cpu_io_ctx_, GGML_TYPE_F32, n_embd_, 1);
        c_miss_ids_.assign(static_cast<size_t>(n_used) + 1, nullptr);
        c_miss_weights_.assign(static_cast<size_t>(n_used) + 1, nullptr);
        for (int32_t m = 1; m <= n_used; ++m) {
            c_miss_ids_[static_cast<size_t>(m)]     = ggml_new_tensor_2d(cpu_io_ctx_, GGML_TYPE_I32, m, 1);
            c_miss_weights_[static_cast<size_t>(m)] = ggml_new_tensor_3d(cpu_io_ctx_, GGML_TYPE_F32, 1, m, 1);
        }
        // O6: alias h_moe_in_ / h_miss_sum_ directly in pin_base_ when aligned and supported (freed before pin_buf_/pin_fallback_).
        const size_t cpu_align = std::max<size_t>(ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()), 64u);
        const bool pin_aligned =
            (reinterpret_cast<uintptr_t>(pin_base_) % cpu_align) == 0u &&
            (reinterpret_cast<uintptr_t>(h_moe_in_) % cpu_align) == 0u &&
            (reinterpret_cast<uintptr_t>(h_miss_sum_) % cpu_align) == 0u;
        cpu_pin_alias_buf_ = pin_aligned ? ggml_backend_cpu_buffer_from_ptr(pin_base_, pin_sz) : nullptr;
        const bool aliased = cpu_pin_alias_buf_ &&
            ggml_backend_tensor_alloc(cpu_pin_alias_buf_, c_moe_in_, h_moe_in_) == GGML_STATUS_SUCCESS &&
            ggml_backend_tensor_alloc(cpu_pin_alias_buf_, c_miss_sum_, h_miss_sum_) == GGML_STATUS_SUCCESS;
        if (!aliased && cpu_pin_alias_buf_) {
            ggml_backend_buffer_free(cpu_pin_alias_buf_);
            cpu_pin_alias_buf_ = nullptr;
            c_moe_in_->data = nullptr; c_moe_in_->buffer = nullptr;
            c_miss_sum_->data = nullptr; c_miss_sum_->buffer = nullptr;
        }
        cpu_io_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(cpu_io_ctx_, ggml_backend_cpu_buffer_type());
        pre_moe_galloc_    = ggml_gallocr_new(gpu_buft);
        static_gpu_galloc_ = ggml_gallocr_new(gpu_buft);
        cpu_galloc_        = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        if (!cpu_io_buf_ || !pre_moe_galloc_ || !static_gpu_galloc_ || !cpu_galloc_) {
            free_staging();
            if (err_out) { *err_out = "failed allocating hybrid split gallocr/CPU IO buffers"; }
            return false;
        }
    }
    return true;
}

bool MoESplitHybridExecutor::init(
        const NativeWeightModel & model,
        ExpertCache *             cache,
        PleStorageTable *         ple_table,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            gpu_backend,
        ggml_backend_t            cpu_backend,
        bool                      use_flash_attn,
        bool                      overlap_cpu_gpu,
        int32_t                   max_mask_nkv,
        bool                      qsa_active,
        bool                      qsa_use_li_op,
        bool                      qsa_use_topk_mask_op,
        std::string *             err_out) {
    SingleThreadOwner::ScopedGuard guard(decode_owner_);
    if (!guard) {
        if (err_out) { *err_out = "concurrent decode-thread violation in MoESplitHybridExecutor::init"; }
        return false;
    }
    destroy();

    HybridSplitPlan p = validate_hybrid_split_support(model, err_out);
    if (!p.supported) { return false; }
    if (p.has_ple_ngram && ple_table != nullptr) {
        if (!ple_table->is_open() || ple_table->row_bytes() != p.ple_row_bytes) {
            if (err_out) { *err_out = "PLE storage table mismatch against model row_bytes"; }
            return false;
        }
    }
    if (p.has_ple_ngram && ple_table == nullptr &&
        (!model.per_layer_tok_embd() || !model.per_layer_tok_embd()->data)) {
        if (err_out) { *err_out = "hybrid split executor requires open PleStorageTable for unbound PLE tensor"; }
        return false;
    }

    model_                = &model;
    cache_                = cache;
    ple_table_            = ple_table;
    gpu_dev_              = gpu_dev;
    gpu_backend_          = gpu_backend;
    cpu_backend_          = cpu_backend;
    use_flash_attn_       = use_flash_attn;
    overlap_cpu_gpu_      = overlap_cpu_gpu;
    qsa_active_           = qsa_active;
    qsa_use_li_op_        = qsa_use_li_op;
    qsa_use_topk_mask_op_ = qsa_use_topk_mask_op;
    plan_                 = std::move(p);
    n_embd_               = static_cast<int32_t>(model.arch().n_embd);
    n_vocab_              = static_cast<int32_t>(model.arch().n_vocab);
    hc_                   = model.arch().hc.enabled ? model.arch().hc.count : 1;
    max_mask_nkv_         = (max_mask_nkv > 0) ? max_mask_nkv : 4096;
    qsa_kpool_            = model.arch().indexer.enabled ? static_cast<int32_t>(model.arch().indexer.kpool) : 0;
    qsa_max_n_pool_       = (qsa_kpool_ >= 2) ? std::max<int32_t>(1, max_mask_nkv_ / qsa_kpool_) : 1;
    qsa_max_n_new_        = 2;
    initialized_          = true;

    if (!reacquire_buffers(err_out)) {
        destroy();
        return false;
    }
    return true;
}

void MoESplitHybridExecutor::release_buffers() {
    SingleThreadOwner::ScopedGuard guard(decode_owner_);
    if (!guard) { return; }
    if (cache_) { cache_->flush_promotions(); }
    if (gpu_backend_) { ggml_backend_synchronize(gpu_backend_); }
    free_nkv_graphs();
    free_static_subgraphs();
    free_staging();
    ready_ = false;
}

bool MoESplitHybridExecutor::reacquire_buffers(std::string * err_out) {
    SingleThreadOwner::ScopedGuard guard(decode_owner_);
    if (!guard) {
        if (err_out) { *err_out = "concurrent decode-thread violation in reacquire_buffers"; }
        return false;
    }
    if (!initialized_ || !model_) { return false; }
    const uint64_t cur_gen = (cache_ && cache_->active()) ? cache_->arena_generation() : 0;
    const uint64_t cur_glm = (cache_ && cache_->glm_coordinator()) ? cache_->glm_coordinator()->graph_bucket_epoch() : 0u;
    if (ready_ && built_arena_gen_ == cur_gen && built_glm_epoch_ == cur_glm) { return true; }
    if (has_failed_arena_gen_ && failed_arena_gen_ == cur_gen && failed_glm_epoch_ == cur_glm) { return false; }
    release_buffers();
    if (fail_next_reacquire_.exchange(false, std::memory_order_acq_rel)) {
        if (err_out) { *err_out = "injected_reacquire_failure"; }
        has_failed_arena_gen_ = true;
        failed_arena_gen_ = cur_gen;
        failed_glm_epoch_ = cur_glm;
        return false;
    }

    if (!allocate_staging(err_out)) {
        has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; failed_glm_epoch_ = cur_glm;
        return false;
    }
    if (cache_ && cache_->active() && gpu_dev_) {
        if (!build_static_subgraphs()) {
            if (err_out) { *err_out = "failed building hybrid split static subgraphs"; }
            release_buffers();
            has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; failed_glm_epoch_ = cur_glm;
            return false;
        }
    }
    has_failed_arena_gen_ = false; failed_arena_gen_ = 0; failed_glm_epoch_ = 0;
    ready_ = true;
    return true;
}

void MoESplitHybridExecutor::destroy() {
    SingleThreadOwner::ScopedGuard guard(decode_owner_);
    if (!guard) { return; }
    release_buffers();
    model_ = nullptr;
    cache_ = nullptr;
    ple_table_ = nullptr;
    gpu_dev_ = nullptr;
    gpu_backend_ = nullptr;
    cpu_backend_ = nullptr;
    plan_ = HybridSplitPlan{};
    initialized_ = false;
    has_failed_arena_gen_ = false;
    failed_arena_gen_ = 0;
    failed_glm_epoch_ = 0;
}

uint64_t MoESplitHybridExecutor::io_vram_bytes() const {
    uint64_t total = io_buf_ ? static_cast<uint64_t>(ggml_backend_buffer_get_size(io_buf_)) : 0;
    if (static_gpu_galloc_) { total += static_cast<uint64_t>(ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0)); }
    if (pre_moe_galloc_)    { total += static_cast<uint64_t>(ggml_gallocr_get_buffer_size(pre_moe_galloc_, 0)); }
    return total;
}

bool MoESplitHybridExecutor::compute_token_ple_rows(
        int32_t                token_id,
        const int32_t *        prev_tokens,
        std::vector<int32_t> & out_rows,
        std::string *          err_out) const {
    if (!ready_ || !model_ || !plan_.has_ple_ngram) {
        if (err_out) { *err_out = "PLE row computation unavailable for this model"; }
        return false;
    }
    const auto & spec = model_->arch().ple_ngram;
    if (spec.ngram_size <= 0 || spec.n_heads <= 0) {
        if (err_out) { *err_out = "invalid PLE ngram specification"; }
        return false;
    }
    const int64_t n_prev = spec.ngram_size - 1;
    std::vector<int32_t> missing_prev;
    const int32_t * prev_ptr = prev_tokens;
    if (!prev_ptr && n_prev > 0) {
        missing_prev.assign(static_cast<size_t>(n_prev), -1);
        prev_ptr = missing_prev.data();
    }
    hybrid::compute_qwen4_ple_rows(spec, &token_id, prev_ptr, 1, out_rows);
    return true;
}

bool MoESplitHybridExecutor::gather_ram_resident_ple_rows(std::string * err_out) {
    const ggml_tensor * t = model_->per_layer_tok_embd();
    if (!t || !t->data) {
        if (err_out) { *err_out = "per_layer_tok_embd data null without PleStorageTable"; }
        return false;
    }
    const size_t rb = static_cast<size_t>(plan_.ple_row_bytes);
    const int64_t n_rows = t->ne[1];
    const uint8_t * base = static_cast<const uint8_t *>(t->data);
    for (size_t i = 0; i < ple_rows_scratch_.size(); ++i) {
        const int32_t rid = ple_rows_scratch_[i];
        if (rid < 0 || static_cast<int64_t>(rid) >= n_rows) {
            if (err_out) { *err_out = "PLE row index out of bounds"; }
            return false;
        }
        std::memcpy(ple_raw_host_.data() + i * rb, base + static_cast<size_t>(rid) * rb, rb);
    }
    return true;
}


} // namespace zwaan::native
