// Zwaan Native Split-Tier MoE Decode Executor (Z6.2 Phases B & C).
// Zero llama.cpp dependencies (pure libggml compute + backend event APIs).

#include "zwaan_arch_ops.h"
#include "zwaan_backend.h"
#include "zwaan_moe_split_exec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace zwaan::native {

namespace {

inline void free_sg(ggml_context *& ctx, ggml_cgraph *& gf) {
    if (ctx) { ggml_free(ctx); ctx = nullptr; }
    gf = nullptr;
}

inline uint64_t now_us_se() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline size_t align_up_sz(size_t v, size_t a) {
    if (a <= 1) { return v; }
    const size_t r = v % a;
    return r == 0 ? v : (v + (a - r));
}

} // namespace

MoESplitDecodeExecutor::~MoESplitDecodeExecutor() { destroy(); }

void MoESplitDecodeExecutor::free_nkv_graphs() {
    free_sg(pre_0_.ctx, pre_0_.gf);
    for (auto & row : post_pre_) { for (auto & sg : row) { free_sg(sg.ctx, sg.gf); } }
    post_pre_.clear();
    built_n_kv_ = 0;
    built_n_kv_swa_ = 0;
    built_kv_tag_ = nullptr;
    built_kv_fingerprint_ = 0;
    pre_moe_graphs_prebound_ = false;
}

void MoESplitDecodeExecutor::free_static_subgraphs() {
    for (auto & row : branch_)       { for (auto & sg : row) { free_sg(sg.ctx, sg.gf); } }
    for (auto & sg : hit_experts_)   { free_sg(sg.ctx, sg.gf); }
    for (auto & row : hit_experts_g_){ for (auto & sg : row) { free_sg(sg.ctx, sg.gf); } }
    for (auto & row : cpu_miss_)     { for (auto & sg : row) { free_sg(sg.ctx, sg.gf); } }
    for (int m = 0; m < 3; ++m)      { free_sg(post_lm_[m].ctx, post_lm_[m].gf); }
    branch_.clear();
    layer_has_shared_ffn_.clear();
    layer_mode_.clear();
    layer_group_id_.clear();
    hit_experts_.clear();
    hit_experts_g_.clear();
    cpu_miss_.clear();
    built_arena_gen_ = 0;
    built_glm_epoch_ = 0;
    static_graphs_prebound_ = false;
    cpu_graphs_prebound_ = false;
}

void MoESplitDecodeExecutor::free_io_buffers() {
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
    io_h_state_ = io_ffn_inp_ = io_d2h_pkt_ = io_moe_in_ = io_topk_ = io_weights_ = nullptr;
    d2h_pkt_bytes_ = 0;
    io_mlp_out_ = io_hit_sum_ = io_miss_sum_ = io_pos_ = io_kv_idx_ = io_kv_idx_swa_ = nullptr;
    io_mask_ = io_mask_swa_ = io_logits_ = io_argmax_ = io_logits_sum_ = nullptr;
    io_hit_pkt_.clear(); hit_pkt_bytes_.clear(); hit_slots_stride_b_ = 0;
    io_hit_slots_.clear(); io_hit_weights_.clear();
    if (cpu_io_ctx_) { ggml_free(cpu_io_ctx_); cpu_io_ctx_ = nullptr; }
    if (cpu_io_buf_) { ggml_backend_buffer_free(cpu_io_buf_); cpu_io_buf_ = nullptr; }
    if (cpu_pin_alias_buf_) { ggml_backend_buffer_free(cpu_pin_alias_buf_); cpu_pin_alias_buf_ = nullptr; }
    c_moe_in_ = c_miss_sum_ = nullptr;
    c_miss_ids_.clear(); c_miss_weights_.clear();
    if (pin_buf_) { ggml_backend_buffer_free(pin_buf_); pin_buf_ = nullptr; }
    pin_base_ = nullptr;
    pin_fallback_.clear(); pin_fallback_.shrink_to_fit();
    h_embd_ = h_moe_in_ = h_weights_ = h_hit_weights_ = h_miss_sum_ = h_logits_sum_ = nullptr;
    h_d2h_pkt_ = h_hit_pkt_ = nullptr;
    h_topk_ = h_hit_slots_ = h_pos_ = h_argmax_ = nullptr; h_kv_idx_ = h_kv_idx_swa_ = nullptr;
    pp_scratch_.release();
}

void MoESplitDecodeExecutor::release_buffers() {
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) { return; }
    if (cache_) { cache_->flush_promotions(); }
    if (gpu_backend_) { ggml_backend_synchronize(gpu_backend_); }
    free_nkv_graphs();
    free_static_subgraphs();
    free_io_buffers();
    ready_ = false;
}

bool MoESplitDecodeExecutor::has_buffers() const {
    return io_buf_ != nullptr || pre_moe_galloc_ != nullptr ||
           static_gpu_galloc_ != nullptr || cpu_galloc_ != nullptr ||
           cpu_io_buf_ != nullptr || cpu_pin_alias_buf_ != nullptr || pin_buf_ != nullptr ||
           pre_0_.ctx != nullptr || !post_pre_.empty() ||
           !branch_.empty() || !hit_experts_.empty() ||
           !cpu_miss_.empty() || post_lm_[0].ctx != nullptr;
}

void MoESplitDecodeExecutor::destroy() {
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) { return; }
    release_buffers();
    model_ = nullptr;
    cache_ = nullptr;
    gpu_dev_ = nullptr;
    gpu_backend_ = nullptr;
    cpu_backend_ = nullptr;
    initialized_ = false;
    has_failed_arena_gen_ = false;
    failed_arena_gen_ = 0;
    failed_glm_epoch_ = 0;
}

uint64_t MoESplitDecodeExecutor::io_vram_bytes() const {
    uint64_t total = 0;
    if (io_buf_) { total += static_cast<uint64_t>(ggml_backend_buffer_get_size(io_buf_)); }
    if (static_gpu_galloc_) { total += static_cast<uint64_t>(ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0)); }
    if (pre_moe_galloc_)    { total += static_cast<uint64_t>(ggml_gallocr_get_buffer_size(pre_moe_galloc_, 0)); }
    return total;
}


uint64_t MoESplitDecodeExecutor::estimate_vram_bytes(
        const NativeWeightModel & model,
        int32_t                   max_mask_nkv,
        int32_t                   max_mask_swa_nkv,
        bool                      use_flash_attn) {
    const auto & arch = model.arch();
    const uint64_t n_embd  = static_cast<uint64_t>(std::max<int64_t>(1, arch.n_embd));
    const uint64_t n_vocab = static_cast<uint64_t>(std::max<int64_t>(1, arch.n_vocab));
    const uint64_t n_used  = static_cast<uint64_t>(std::max<int64_t>(1, arch.moe.n_expert_used));
    const uint64_t n_exp   = static_cast<uint64_t>(std::max<int64_t>(1, arch.moe.n_expert));
    const uint64_t mask_eb = use_flash_attn ? 2ULL : 4ULL;
    const uint64_t gm      = static_cast<uint64_t>(std::max<int32_t>(256, max_mask_nkv));
    const uint64_t sm      = static_cast<uint64_t>(std::max<int32_t>(256, max_mask_swa_nkv > 0 ? max_mask_swa_nkv : max_mask_nkv));

    // 1. Persistent io_buf_ tensors (aligned up generously for CUDA 256B tensor alignment).
    uint64_t io = align_up_sz(static_cast<size_t>(n_embd * 4), 256) * 6ULL
                + align_up_sz(static_cast<size_t>(n_vocab * 4), 256)
                + align_up_sz(static_cast<size_t>(gm * mask_eb), 256)
                + align_up_sz(static_cast<size_t>(sm * mask_eb), 256)
                + align_up_sz(static_cast<size_t>(n_used * 8), 256) * 6ULL
                + 8192ULL;

    // 2. Conservative pre_moe_galloc_ peak (QKV/ROPE/FA/router + Standard-attn KQ scratch).
    int64_t max_q_dim = std::max<int64_t>(arch.n_embd, arch.n_head * arch.head_dim_k);
    int64_t max_v_dim = std::max<int64_t>(arch.n_embd_v_gqa, arch.n_head * arch.head_dim_v);
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        max_q_dim = std::max<int64_t>(max_q_dim, arch.n_head * arch.head_dim_k_at(il));
        max_v_dim = std::max<int64_t>(max_v_dim, arch.n_head * arch.head_dim_v_at(il));
    }
    uint64_t pre_ws = static_cast<uint64_t>(max_q_dim + max_v_dim) * 16ULL
                    + n_exp * 16ULL + n_embd * 32ULL + (1ULL << 20);
    if (!use_flash_attn) {
        // Standard attention materializes KQ probabilities [gm, n_head] + transposed V [max_v_dim, gm].
        const uint64_t std_nkv = std::max<uint64_t>(gm, sm);
        pre_ws += std_nkv * static_cast<uint64_t>(std::max<int64_t>(arch.n_embd_v_gqa, 2048)) * 2ULL
                + std_nkv * static_cast<uint64_t>(std::max<int64_t>(arch.n_head, 1)) * 8ULL;
    }

    // 3. Conservative static_gpu_galloc_ peak (shared_ffn / hit_experts / lm_head logits).
    int64_t max_ff = std::max<int64_t>(arch.n_embd * 4, arch.n_ff);
    for (const auto & lw : model.layers()) {
        if (lw.ffn_gate) { max_ff = std::max<int64_t>(max_ff, lw.ffn_gate->ne[1]); }
        if (lw.ffn_down_exps) { max_ff = std::max<int64_t>(max_ff, lw.ffn_down_exps->ne[0]); }
    }
    const uint64_t static_ws = static_cast<uint64_t>(max_ff) * n_used * 8ULL
                             + n_vocab * 8ULL
                             + n_embd * n_used * 8ULL
                             + (1ULL << 20);
    return align_up_sz(static_cast<size_t>(io + pre_ws + static_ws), 4096);
}

bool MoESplitDecodeExecutor::init(
        const NativeWeightModel & model,
        ExpertCache &             cache,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            gpu_backend,
        ggml_backend_t            cpu_backend,
        bool                      use_flash_attn,
        bool                      overlap_cpu_gpu,
        std::string *             err_out,
        int32_t                   max_mask_nkv,
        int32_t                   max_mask_swa_nkv) {
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) {
        if (err_out) { *err_out = "concurrent decode-thread ownership violation in MoESplitDecodeExecutor::init"; }
        return false;
    }
    destroy();
    const auto & arch = model.arch();
    if (!gpu_dev || !gpu_backend || !cpu_backend || !cache.active() || !arch.moe.enabled) {
        if (err_out) { *err_out = "split executor requires GPU backend, active ExpertCache, and MoE model"; }
        return false;
    }
    if (is_hybrid_arch(arch.kind) || arch.hybrid.enabled || arch.hybrid.gated_q_proj ||
        arch.mla.present || arch.hc.enabled || arch.indexer.enabled || arch.ple_ngram.enabled ||
        arch.ple_dim > 0 || arch.moe.n_expert_used <= 0 || arch.moe.n_expert_used > 32) {
        if (err_out) { *err_out = "split executor unsupported for hybrid/PLE/MLA/HC/QSA/gated-Q/invalid n_expert_used"; }
        return false;
    }
    // Every layer must have non-expert weights on GPU with split-QKV attention and either dense FFN or MoE.
    layer_is_dense_.assign(static_cast<size_t>(arch.n_layers), 0u);
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = model.layers()[static_cast<size_t>(il)];
        if (!lw.on_gpu || !lw.wq || !lw.wo ||
            lw.wqkv || lw.wqkv_z || lw.wqkv_gate || lw.ssm_in ||
            lw.per_layer_inp_gate || lw.per_layer_proj) {
            if (err_out) { *err_out = "split executor unsupported attention/non-expert layer layout (requires split Q/O on GPU)"; }
            return false;
        }
        const bool is_moe = (lw.ffn_gate_inp != nullptr);
        const bool is_dense = (!is_moe && lw.ffn_gate && lw.ffn_up && lw.ffn_down);
        if (is_dense) {
            layer_is_dense_[static_cast<size_t>(il)] = 1u;
            continue;
        }
        if (!is_moe || !lw.ffn_down_exps ||
            (!lw.ffn_gate_up_exps && (!lw.ffn_gate_exps || !lw.ffn_up_exps))) {
            if (err_out) { *err_out = "split executor unsupported FFN layer layout (neither dense FFN nor MoE)"; }
            return false;
        }
        if (arch.kind == ArchKind::Gemma4Moe &&
            (!lw.ffn_gate || !lw.ffn_up || !lw.ffn_down || !lw.ffn_norm ||
             !lw.ffn_pre_norm_2 || !lw.ffn_post_norm_1 || !lw.ffn_post_norm_2 || !lw.ffn_gate_inp_s)) {
            if (err_out) { *err_out = "missing required Gemma4 shared FFN or router scale tensors"; }
            return false;
        }
    }
    if (!model.output() || !model.output_norm()) {
        if (err_out) { *err_out = "missing output/output_norm tensors"; }
        return false;
    }

    model_           = &model;
    cache_           = &cache;
    gpu_dev_         = gpu_dev;
    gpu_backend_     = gpu_backend;
    cpu_backend_     = cpu_backend;
    use_flash_attn_  = use_flash_attn;
    overlap_cpu_gpu_ = overlap_cpu_gpu;
    is_gemma4_moe_   = (arch.kind == ArchKind::Gemma4Moe);
    n_layers_        = static_cast<int32_t>(arch.n_layers);
    n_embd_          = static_cast<int32_t>(arch.n_embd);
    n_vocab_         = static_cast<int32_t>(arch.n_vocab);
    n_used_          = static_cast<int32_t>(arch.moe.n_expert_used);
    // Dynamically sized to caller's padded KV capacity (4096 fallback only if caller passes 0).
    max_mask_nkv_     = (max_mask_nkv > 0) ? max_mask_nkv : 4096;
    max_mask_swa_nkv_ = (max_mask_swa_nkv > 0) ? std::min(max_mask_swa_nkv, max_mask_nkv_) : max_mask_nkv_;

    has_global_l_ = false;
    has_swa_l_ = false;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                            arch.is_swa_layer[static_cast<size_t>(il)] != 0;
        if (is_swa) { has_swa_l_ = true; } else { has_global_l_ = true; }
    }

    initialized_ = true;
    if (!reacquire_buffers(err_out)) {
        destroy();
        return false;
    }
    return true;
}

bool MoESplitDecodeExecutor::reacquire_buffers(std::string * err_out) {
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) {
        if (err_out) { *err_out = "concurrent decode-thread ownership violation in reacquire_buffers"; }
        return false;
    }
    if (!initialized_ || !model_ || !cache_ || !cache_->active() || !gpu_dev_ || !gpu_backend_ || !cpu_backend_) {
        if (err_out) { *err_out = "split executor cannot reacquire buffers without active cache"; }
        return false;
    }
    const uint64_t cur_gen = cache_->arena_generation();
    const uint64_t cur_glm = cache_->glm_coordinator() ? cache_->glm_coordinator()->graph_bucket_epoch() : 0u;
    if (ready_ && built_arena_gen_ == cur_gen && built_glm_epoch_ == cur_glm) { return true; }
    if (has_failed_arena_gen_ && failed_arena_gen_ == cur_gen && failed_glm_epoch_ == cur_glm) {
        if (err_out) { *err_out = "split-exec static subgraph build previously failed for this arena generation"; }
        return false;
    }
    release_buffers();
    if (fail_next_reacquire_.exchange(false, std::memory_order_acq_rel)) {
        if (err_out) { *err_out = "injected_reacquire_failure"; }
        has_failed_arena_gen_ = true;
        failed_arena_gen_ = cur_gen;
        failed_glm_epoch_ = cur_glm;
        return false;
    }

    // Pre-alloc VRAM reserve guard: fail closed cleanly instead of tripping device OOM on regrowth.
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(gpu_dev_, &free_vram, &total_vram);
    const uint64_t est_vram = estimate_vram_bytes(*model_, max_mask_nkv_, max_mask_swa_nkv_, use_flash_attn_);
    const uint64_t reserve_b = cache_->vram_reserve_bytes();
    if (total_vram > 0 && reserve_b > 0 &&
        (static_cast<uint64_t>(free_vram) <= reserve_b ||
         static_cast<uint64_t>(free_vram) - reserve_b < est_vram)) {
        if (err_out) { *err_out = "insufficient free VRAM above reserve to acquire split-exec buffers"; }
        has_failed_arena_gen_ = true;
        failed_arena_gen_ = cur_gen;
        failed_glm_epoch_ = cur_glm;
        return false;
    }

    // 1. Allocate persistent GPU IO buffer with coalesced D2H [moe_in|topk|weights] and H2D [hit_slots|hit_weights] packets.
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(gpu_buft), 256u);
    const size_t io_meta = ggml_tensor_overhead() * static_cast<size_t>(48 + 3 * n_used_) + 2048;
    io_ctx_ = ggml_init({io_meta, nullptr, true});
    if (!io_ctx_) {
        release_buffers();
        has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; failed_glm_epoch_ = cur_glm;
        return false;
    }

    const ggml_type mask_t = use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const size_t d2h_embd_b = align_up_sz(static_cast<size_t>(n_embd_) * sizeof(float), align);
    const size_t d2h_k_b    = align_up_sz(static_cast<size_t>(n_used_) * sizeof(int32_t), align);
    const size_t d2h_w_b    = static_cast<size_t>(n_used_) * sizeof(float);
    d2h_pkt_bytes_ = d2h_embd_b + d2h_k_b + d2h_w_b;
    hit_slots_stride_b_ = align_up_sz(static_cast<size_t>(n_used_) * sizeof(int32_t), align);

    io_h_state_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_ffn_inp_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_d2h_pkt_    = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I8, static_cast<int64_t>(d2h_pkt_bytes_));
    io_moe_in_     = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_topk_       = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_I32, n_used_, 1);
    io_weights_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_used_, 1);
    io_mlp_out_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_hit_sum_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_miss_sum_   = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_pos_        = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, 1);
    io_kv_idx_     = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I64, 1);
    if (has_swa_l_)    { io_kv_idx_swa_ = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I64, 1); }
    if (has_global_l_) { io_mask_ = ggml_new_tensor_4d(io_ctx_, mask_t, max_mask_nkv_, 1, 1, 1); }
    if (has_swa_l_)    { io_mask_swa_ = ggml_new_tensor_4d(io_ctx_, mask_t, max_mask_swa_nkv_, 1, 1, 1); }
    io_logits_     = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_vocab_, 1);
    io_argmax_     = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, 1);
    io_logits_sum_ = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_F32, 1);
    io_hit_pkt_.assign(static_cast<size_t>(n_used_) + 1, nullptr);
    hit_pkt_bytes_.assign(static_cast<size_t>(n_used_) + 1, 0);
    io_hit_slots_.assign(static_cast<size_t>(n_used_) + 1, nullptr);
    io_hit_weights_.assign(static_cast<size_t>(n_used_) + 1, nullptr);
    for (int32_t h = 1; h <= n_used_; ++h) {
        const size_t hs = static_cast<size_t>(h);
        hit_pkt_bytes_[hs]  = hit_slots_stride_b_ + hs * sizeof(float);
        io_hit_pkt_[hs]     = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I8, static_cast<int64_t>(hit_pkt_bytes_[hs]));
        io_hit_slots_[hs]   = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_I32, h, 1);
        io_hit_weights_[hs] = ggml_new_tensor_3d(io_ctx_, GGML_TYPE_F32, 1, h, 1);
    }

    size_t io_cur = 0;
    auto plan_off = [&](ggml_tensor * t) -> size_t {
        if (!t) { return 0; }
        const size_t off = align_up_sz(io_cur, align);
        io_cur = off + ggml_backend_buft_get_alloc_size(gpu_buft, t);
        return off;
    };
    const size_t off_h_state  = plan_off(io_h_state_);
    const size_t off_ffn_inp  = plan_off(io_ffn_inp_);
    const size_t off_d2h_pkt  = align_up_sz(io_cur, align);
    io_cur = off_d2h_pkt + align_up_sz(d2h_pkt_bytes_, align);
    const size_t off_mlp_out  = plan_off(io_mlp_out_);
    const size_t off_hit_sum  = plan_off(io_hit_sum_);
    const size_t off_miss_sum = plan_off(io_miss_sum_);
    const size_t off_pos      = plan_off(io_pos_);
    const size_t off_kv_idx   = plan_off(io_kv_idx_);
    const size_t off_kv_swa   = plan_off(io_kv_idx_swa_);
    const size_t off_mask     = plan_off(io_mask_);
    const size_t off_mask_swa = plan_off(io_mask_swa_);
    const size_t off_logits   = plan_off(io_logits_);
    const size_t off_argmax   = plan_off(io_argmax_);
    const size_t off_lgs_sum  = plan_off(io_logits_sum_);
    std::vector<size_t> off_hit_pkt(static_cast<size_t>(n_used_) + 1, 0);
    for (int32_t h = 1; h <= n_used_; ++h) {
        const size_t hs = static_cast<size_t>(h);
        off_hit_pkt[hs] = align_up_sz(io_cur, align);
        io_cur = off_hit_pkt[hs] + align_up_sz(hit_pkt_bytes_[hs], align);
    }
    const size_t io_total = align_up_sz(io_cur, align);
    io_buf_ = ggml_backend_buft_alloc_buffer(gpu_buft, io_total);
    if (!io_buf_) {
        if (err_out) { *err_out = "failed allocating split-exec GPU IO buffer"; }
        release_buffers();
        has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; failed_glm_epoch_ = cur_glm;
        return false;
    }
    uint8_t * io_base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(io_buf_));
    auto bind_io = [&](ggml_tensor * t, size_t off) -> bool {
        return !t || ggml_backend_tensor_alloc(io_buf_, t, io_base + off) == GGML_STATUS_SUCCESS;
    };
    bool bind_ok = bind_io(io_h_state_, off_h_state) && bind_io(io_ffn_inp_, off_ffn_inp) &&
                   bind_io(io_d2h_pkt_, off_d2h_pkt) &&
                   bind_io(io_moe_in_, off_d2h_pkt) &&
                   bind_io(io_topk_, off_d2h_pkt + d2h_embd_b) &&
                   bind_io(io_weights_, off_d2h_pkt + d2h_embd_b + d2h_k_b) &&
                   bind_io(io_mlp_out_, off_mlp_out) && bind_io(io_hit_sum_, off_hit_sum) &&
                   bind_io(io_miss_sum_, off_miss_sum) && bind_io(io_pos_, off_pos) &&
                   bind_io(io_kv_idx_, off_kv_idx) && bind_io(io_kv_idx_swa_, off_kv_swa) &&
                   bind_io(io_mask_, off_mask) && bind_io(io_mask_swa_, off_mask_swa) &&
                   bind_io(io_logits_, off_logits) && bind_io(io_argmax_, off_argmax) &&
                   bind_io(io_logits_sum_, off_lgs_sum);
    for (int32_t h = 1; h <= n_used_ && bind_ok; ++h) {
        const size_t hs = static_cast<size_t>(h);
        bind_ok = bind_io(io_hit_pkt_[hs], off_hit_pkt[hs]) &&
                  bind_io(io_hit_slots_[hs], off_hit_pkt[hs]) &&
                  bind_io(io_hit_weights_[hs], off_hit_pkt[hs] + hit_slots_stride_b_);
    }
    if (!bind_ok) {
        if (err_out) { *err_out = "failed binding split-exec GPU IO tensors"; }
        release_buffers();
        has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; failed_glm_epoch_ = cur_glm;
        return false;
    }

    // 2. Allocate pinned host staging buffer matching coalesced D2H and H2D packet layouts.
    const size_t embd_b    = align_up_sz(static_cast<size_t>(n_embd_) * sizeof(float), align);
    const size_t d2h_pin_b = align_up_sz(d2h_pkt_bytes_, align);
    const size_t hit_pin_b = align_up_sz(hit_slots_stride_b_ + static_cast<size_t>(n_used_) * sizeof(float), align);
    const size_t pin_sz    = align_up_sz(embd_b * 2 + d2h_pin_b + hit_pin_b + 512, 4096);
    ggml_backend_buffer_type_t host_buft = zwaan_backend_host_buffer_type(gpu_dev_);
    if (host_buft) {
        pin_buf_ = ggml_backend_buft_alloc_buffer(host_buft, pin_sz);
        if (pin_buf_) { pin_base_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pin_buf_)); }
    }
    if (!pin_base_) { pin_fallback_.resize(pin_sz); pin_base_ = pin_fallback_.data(); }
    size_t po = 0;
    h_embd_        = reinterpret_cast<float *>(pin_base_ + po);   po += embd_b;
    h_miss_sum_    = reinterpret_cast<float *>(pin_base_ + po);   po += embd_b;
    h_d2h_pkt_     = pin_base_ + po;                              po += d2h_pin_b;
    h_moe_in_      = reinterpret_cast<float *>(h_d2h_pkt_);
    h_topk_        = reinterpret_cast<int32_t *>(h_d2h_pkt_ + d2h_embd_b);
    h_weights_     = reinterpret_cast<float *>(h_d2h_pkt_ + d2h_embd_b + d2h_k_b);
    h_hit_pkt_     = pin_base_ + po;                              po += hit_pin_b;
    h_hit_slots_   = reinterpret_cast<int32_t *>(h_hit_pkt_);
    h_hit_weights_ = reinterpret_cast<float *>(h_hit_pkt_ + hit_slots_stride_b_);
    h_pos_         = reinterpret_cast<int32_t *>(pin_base_ + po); po += 64;
    h_kv_idx_      = reinterpret_cast<int64_t *>(pin_base_ + po); po += 64;
    h_kv_idx_swa_  = reinterpret_cast<int64_t *>(pin_base_ + po); po += 64;
    h_argmax_      = reinterpret_cast<int32_t *>(pin_base_ + po); po += 64;
    h_logits_sum_  = reinterpret_cast<float *>(pin_base_ + po);   po += 64;

    // 3. Allocate CPU IO context for cpu_miss[il][m].
    const size_t cpu_meta = ggml_tensor_overhead() * static_cast<size_t>(8 + 2 * n_used_) + 1024;
    cpu_io_ctx_ = ggml_init({cpu_meta, nullptr, true});
    if (!cpu_io_ctx_) { release_buffers(); has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; failed_glm_epoch_ = cur_glm; return false; }
    c_moe_in_   = ggml_new_tensor_2d(cpu_io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    c_miss_sum_ = ggml_new_tensor_2d(cpu_io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    c_miss_ids_.assign(static_cast<size_t>(n_used_) + 1, nullptr);
    c_miss_weights_.assign(static_cast<size_t>(n_used_) + 1, nullptr);
    for (int32_t m = 1; m <= n_used_; ++m) {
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
    if (!cpu_io_buf_) { release_buffers(); has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; failed_glm_epoch_ = cur_glm; return false; }

    // 4. Isolated transient scratch allocators (pre_moe_ vs static GPU vs CPU miss).
    pre_moe_galloc_    = ggml_gallocr_new(gpu_buft);
    static_gpu_galloc_ = ggml_gallocr_new(gpu_buft);
    cpu_galloc_        = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!pre_moe_galloc_ || !static_gpu_galloc_ || !cpu_galloc_) {
        release_buffers(); has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; failed_glm_epoch_ = cur_glm; return false;
    }

    if (!build_static_subgraphs()) {
        if (err_out) { *err_out = "failed building split-exec static subgraphs"; }
        release_buffers();
        has_failed_arena_gen_ = true;
        failed_arena_gen_ = cur_gen;
        failed_glm_epoch_ = cur_glm;
        return false;
    }
    has_failed_arena_gen_ = false;
    failed_arena_gen_ = 0;
    failed_glm_epoch_ = 0;
    ready_ = true;
    return true;
}


SplitDecodeStepResult MoESplitDecodeExecutor::run_token(
        int32_t                   n_kv,
        int32_t                   pos_val,
        int64_t                   kv_slot,
        const float *             embd_host_f32,
        const void *              mask_global,
        size_t                    mask_global_bytes,
        const void *              mask_swa,
        size_t                    mask_swa_bytes,
        const NativeKvCache *     kv_contig,
        const PagedKvCache *      kv_paged,
        uint64_t                  step_id,
        bool                      want_gpu_argmax,
        float *                   logits_host_out,
        const std::atomic<bool> * cancel_flag,
        RoutingRingBuffer *       routing_ring,
        uint32_t                  routing_step) {
    SplitDecodeStepResult res{};
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) {
        res.error = "concurrent decode-thread ownership violation in MoESplitDecodeExecutor::run_token";
        return res;
    }
    if (!ready_ || !cache_ || !cache_->active()) {
        res.error = "split executor not ready";
        return res;
    }
    ExpertCache::ScopedDecodeOwner ec_owner = cache_->acquire_decode_owner();
    if (!ec_owner) {
        res.error = "concurrent decode-thread ownership violation in ExpertCache";
        return res;
    }
    uint64_t step_syncs = 0;
    const uint64_t cur_arena_gen = cache_->arena_generation();
    const uint64_t cur_glm_epoch = cache_->glm_coordinator() ? cache_->glm_coordinator()->graph_bucket_epoch() : 0u;
    const uint64_t cur_kv_fp = kv_paged ? kv_paged->graph_layout_fingerprint(kv_paged->default_exec_tier())
                                        : (kv_contig ? kv_contig->graph_layout_fingerprint() : 0u);
    if (has_failed_arena_gen_ && failed_arena_gen_ == cur_arena_gen && failed_glm_epoch_ == cur_glm_epoch) {
        res.fallback_monolithic = true;
        res.error = "split-exec static subgraphs unavailable for current arena generation";
        return res;
    }
    bool rebuilt_step = false;
    if (built_arena_gen_ != cur_arena_gen || built_glm_epoch_ != cur_glm_epoch) {
        ggml_backend_synchronize(gpu_backend_);
        step_syncs++;
        if (!build_static_subgraphs()) {
            has_failed_arena_gen_ = true;
            failed_arena_gen_ = cur_arena_gen;
            failed_glm_epoch_ = cur_glm_epoch;
            release_buffers();
            timers_.sync_calls += step_syncs;
            res.sync_calls = step_syncs;
            res.fallback_monolithic = true;
            res.error = "failed rebuilding split-exec static subgraphs after arena resize";
            return res;
        }
        rebuilt_step = true;
        has_failed_arena_gen_ = false;
        failed_arena_gen_ = 0;
        failed_glm_epoch_ = 0;
    }
    const int32_t n_kv_swa = (!kv_paged && kv_contig && kv_contig->is_swa_ring_active())
        ? std::min<int32_t>(n_kv, kv_contig->swa_kv_capacity()) : n_kv;
    const void * kv_tag = kv_paged ? static_cast<const void *>(kv_paged) : static_cast<const void *>(kv_contig);
    if (built_n_kv_ != n_kv || built_n_kv_swa_ != n_kv_swa || built_kv_tag_ != kv_tag || built_kv_fingerprint_ != cur_kv_fp) {
        if (!rebuild_nkv_graphs(n_kv, kv_contig, kv_paged)) {
            timers_.sync_calls += step_syncs;
            res.sync_calls = step_syncs;
            res.fallback_monolithic = true;
            res.error = "failed rebuilding split-exec n_kv graphs";
            return res;
        }
        rebuilt_step = true;
        built_kv_fingerprint_ = cur_kv_fp;
        step_syncs++; // rebuild_nkv_graphs synchronized gpu_backend_
    }
    const bool tp = time_phases_;
    const uint64_t t_step0 = tp ? now_us_se() : 0;
    bool gpu_submitted = false;
    bool kv_mutated = false;
    int32_t pending_hit_slots = 0;
    int32_t global_hit_slots[32]{};
    auto fail_step = [&](bool aborted, const char * msg) -> SplitDecodeStepResult {
        if (gpu_submitted && gpu_backend_) {
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
        }
        if (pending_hit_slots > 0) {
            cache_->release_acquired_slots(global_hit_slots, pending_hit_slots, nullptr, step_id, /*gpu_work_submitted=*/false);
            pending_hit_slots = 0;
        }
        timers_.sync_calls += step_syncs;
        res.ok = false;
        res.aborted = aborted;
        res.kv_mutated = kv_mutated;
        res.fallback_monolithic = !kv_mutated && !aborted;
        res.sync_calls = step_syncs;
        res.error = msg;
        return res;
    };

    // 1. Validate mask capacities before queueing any GPU work, then upload step inputs.
    if ((has_global_l_ && mask_global && mask_global_bytes > 0 &&
         (!io_mask_ || mask_global_bytes > ggml_nbytes(io_mask_))) ||
        (has_swa_l_ && mask_swa && mask_swa_bytes > 0 &&
         (!io_mask_swa_ || mask_swa_bytes > ggml_nbytes(io_mask_swa_)))) {
        return fail_step(false, "mask bytes exceed split-exec io_mask capacity");
    }
    const size_t embd_bytes = static_cast<size_t>(n_embd_) * sizeof(float);
    std::memcpy(h_embd_, embd_host_f32, embd_bytes);
    *h_pos_ = pos_val;
    *h_kv_idx_ = kv_slot;
    gpu_submitted = true;
    ggml_backend_tensor_set_async(gpu_backend_, io_h_state_, h_embd_, 0, embd_bytes);
    ggml_backend_tensor_set_async(gpu_backend_, io_pos_, h_pos_, 0, sizeof(int32_t));
    ggml_backend_tensor_set_async(gpu_backend_, io_kv_idx_, h_kv_idx_, 0, sizeof(int64_t));
    if (io_kv_idx_swa_ && has_swa_l_) {
        *h_kv_idx_swa_ = (!kv_paged && kv_contig && kv_contig->is_swa_ring_active())
            ? static_cast<int64_t>(kv_contig->swa_kv_slot(pos_val))
            : kv_slot;
        ggml_backend_tensor_set_async(gpu_backend_, io_kv_idx_swa_, h_kv_idx_swa_, 0, sizeof(int64_t));
    }
    if (has_global_l_ && mask_global && mask_global_bytes > 0) {
        ggml_backend_tensor_set_async(gpu_backend_, io_mask_, mask_global, 0, mask_global_bytes);
    }
    if (has_swa_l_ && mask_swa && mask_swa_bytes > 0) { ggml_backend_tensor_set_async(gpu_backend_, io_mask_swa_, mask_swa, 0, mask_swa_bytes); }
    if (tp) { timers_.embd_h2d_us += now_us_se() - t_step0; }

    cache_->begin_decode_step(step_id);
    int32_t miss_ids[32];
    float   miss_w[32];

    // 1b. Launch layer 0 pre_moe + single coalesced D2H [moe_in|topk|weights] + sync.
    {
        const uint64_t tr0 = tp ? now_us_se() : 0;
        if (!pre_moe_graphs_prebound_ &&
            (!ggml_gallocr_alloc_graph(pre_moe_galloc_, pre_0_.gf) ||
             ggml_gallocr_get_buffer_size(pre_moe_galloc_, 0) != pre_moe_buf_size_)) {
            return fail_step(false, "pre_0 gallocr invariant violated");
        }
        kv_mutated = true;
        if (ggml_backend_graph_compute_async(gpu_backend_, pre_0_.gf) != GGML_STATUS_SUCCESS) {
            return fail_step(false, "gpu pre_0 compute failed");
        }
        const uint64_t td0 = tp ? now_us_se() : 0;
        ggml_backend_tensor_get_async(gpu_backend_, io_d2h_pkt_, h_d2h_pkt_, 0, d2h_pkt_bytes_);
        ggml_backend_synchronize(gpu_backend_);
        step_syncs++;
        if (tp) {
            const uint64_t tnow = now_us_se();
            const uint64_t sync_dt = tnow - td0;
            pre_only_ema_us_ = (pre_only_ema_us_ <= 0.0)
                ? static_cast<double>(sync_dt)
                : (0.85 * pre_only_ema_us_ + 0.15 * static_cast<double>(sync_dt));
            timers_.router_sync_us += td0 - tr0;
            timers_.act_d2h_us     += sync_dt;
        }
    }

    for (int32_t il = 0; il < n_layers_; ++il) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return fail_step(true, "split decode cancelled");
        }
        const size_t li = static_cast<size_t>(il);
        const uint8_t lmode = (li < layer_mode_.size()) ? layer_mode_[li] : 1u; // 0=Dense,1=Cached,2=GpuDirect,3=CpuFb
        const int32_t gid = (li < layer_group_id_.size()) ? layer_group_id_[li] : -1;
        const bool has_sh = (li < layer_has_shared_ffn_.size() && layer_has_shared_ffn_[li] != 0);

        // 2b. O(k) partition into GPU cache hits (acquire refcount!) vs CPU misses.
        const uint64_t tp0 = tp ? now_us_se() : 0;
        int32_t n_hit = 0, n_miss = 0;
        if (lmode == 1u && gid >= 0) {
            for (int32_t j = 0; j < n_used_; ++j) {
                const int32_t eid = h_topk_[j];
                const float   w   = h_weights_[j];
                const int32_t slot = cache_->lookup_and_acquire(il, eid, true);
                if (slot >= 0) {
                    global_hit_slots[n_hit] = slot;
                    h_hit_slots_[n_hit]     = static_cast<int32_t>(cache_->arena_slot_index(slot));
                    h_hit_weights_[n_hit]   = w;
                    n_hit++;
                } else {
                    miss_ids[static_cast<size_t>(n_miss)] = eid;
                    miss_w[static_cast<size_t>(n_miss)]   = w;
                    n_miss++;
                }
            }
            pending_hit_slots = n_hit;
        } else if (lmode == 2u) {
            n_hit = n_used_;
        } else if (lmode == 3u) {
            for (int32_t j = 0; j < n_used_; ++j) {
                miss_ids[static_cast<size_t>(j)] = h_topk_[j];
                miss_w[static_cast<size_t>(j)]   = h_weights_[j];
            }
            n_miss = n_used_;
        }
        if (routing_ring && lmode != 0u) {
            RoutingRingEntry rec{};
            rec.step = routing_step;
            rec.layer = static_cast<uint16_t>(il);
            rec.k = static_cast<uint8_t>(std::min<int32_t>(n_used_, 32));
            rec.phase = kRoutingPhaseDecode;
            rec.n_tokens_batch = 1u;
            rec.backend_kind = (n_hit == n_used_) ? 1u : 0u;
            for (int32_t j = 0; j < static_cast<int32_t>(rec.k); ++j) { rec.ids[j] = h_topk_[j]; }
            routing_ring->push(rec);
        }
        if (tp) { timers_.partition_us += now_us_se() - tp0; }

        // 2c. Launch ONE fused GPU branch graph.
        const uint64_t tgl0 = tp ? now_us_se() : 0;
        ggml_cgraph * branch_gf = nullptr;
        if (lmode == 0u || lmode == 2u) {
            branch_gf = branch_[li][0].gf;
            if (tp && lmode == 2u) { timers_.hit_launches++; }
            if (tp && has_sh) { timers_.shared_ffn_launches++; }
        } else if (lmode == 1u && n_hit > 0) {
            const size_t hs = static_cast<size_t>(n_hit);
            ggml_backend_tensor_set_async(gpu_backend_, io_hit_pkt_[hs], h_hit_pkt_, 0, hit_pkt_bytes_[hs]);
            branch_gf = has_sh ? branch_[li][hs].gf
                               : hit_experts_g_[static_cast<size_t>(gid)][hs].gf;
            if (tp) { timers_.hit_launches++; if (has_sh) { timers_.shared_ffn_launches++; } }
        } else if (has_sh) {
            branch_gf = branch_[li][0].gf;
            if (tp) { timers_.shared_ffn_launches++; }
        }
        if (branch_gf) {
            if (!static_graphs_prebound_ &&
                (!ggml_gallocr_alloc_graph(static_gpu_galloc_, branch_gf) ||
                 ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0) != static_gpu_buf_size_)) {
                return fail_step(false, "gpu branch compute failed");
            }
            if (ggml_backend_graph_compute_async(gpu_backend_, branch_gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "gpu branch compute failed");
            }
        }
        if (fail_midstep_layer_.load(std::memory_order_acquire) == il &&
            fail_midstep_layer_.exchange(-1, std::memory_order_acq_rel) == il) {
            return fail_step(false, "injected mid-step failure");
        }
        const uint64_t tgl1 = tp ? now_us_se() : 0;
        if (tp) { timers_.gpu_branch_launch_us += tgl1 - tgl0; }

        // Phase B serial mode: sync GPU branch BEFORE starting CPU miss experts so hit gains are isolated.
        if (!overlap_cpu_gpu_ && branch_gf) {
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
            if (tp) {
                const uint64_t sdt = now_us_se() - tgl1;
                timers_.gpu_branch_serial_us += sdt;
                branch_no_cpu_ema_us_ = (branch_no_cpu_ema_us_ <= 0.0)
                    ? static_cast<double>(sdt)
                    : (0.85 * branch_no_cpu_ema_us_ + 0.15 * static_cast<double>(sdt));
            }
        }

        // 2d. Execute CPU miss experts CONCURRENTLY with GPU branch (when overlap_cpu_gpu_ == true).
        const uint64_t tcpu0 = tp ? now_us_se() : 0;
        if (n_miss > 0) {
            const size_t ms = static_cast<size_t>(n_miss);
            if (c_moe_in_->data != h_moe_in_) { std::memcpy(c_moe_in_->data, h_moe_in_, embd_bytes); }
            std::memcpy(c_miss_ids_[ms]->data, miss_ids, ms * sizeof(int32_t));
            std::memcpy(c_miss_weights_[ms]->data, miss_w, ms * sizeof(float));
            if ((!cpu_graphs_prebound_ && !ggml_gallocr_alloc_graph(cpu_galloc_, cpu_miss_[li][ms].gf)) ||
                ggml_backend_graph_compute(cpu_backend_, cpu_miss_[li][ms].gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "cpu miss_experts compute failed");
            }
            if (h_miss_sum_ != c_miss_sum_->data) { std::memcpy(h_miss_sum_, c_miss_sum_->data, embd_bytes); }
            if (tp) { timers_.miss_launches++; }
        }
        const uint64_t tcpu_dt = tp ? (now_us_se() - tcpu0) : 0;
        if (tp) { timers_.cpu_miss_us += tcpu_dt; }

        // Release refcounts using global slot IDs (not group-local arena indices!).
        // In serial mode (!overlap_cpu_gpu_), GPU branch was already synchronized above (OPT-17).
        if (pending_hit_slots > 0) {
            cache_->release_acquired_slots(global_hit_slots, pending_hit_slots, nullptr, step_id, /*gpu_work_submitted=*/overlap_cpu_gpu_);
            pending_hit_slots = 0;
        }
        if (lmode == 1u || lmode == 3u) {
            cache_->observe_layer_decode(il, h_topk_, n_used_, n_hit, step_id);
        }

        // 2e. Async H2D miss_sum + fused post_moe[il]+pre_moe[il+1] (or post_moe[last]+lm_head).
        const uint64_t tj0 = tp ? now_us_se() : 0;
        if (n_miss > 0) {
            ggml_backend_tensor_set_async(gpu_backend_, io_miss_sum_, h_miss_sum_, 0, embd_bytes);
        }
        const size_t pmode = (lmode == 0u) ? 0u : ((n_hit == 0) ? 0u : ((n_miss == 0) ? 1u : 2u));
        if (il + 1 < n_layers_) {
            if ((!pre_moe_graphs_prebound_ &&
                 (!ggml_gallocr_alloc_graph(pre_moe_galloc_, post_pre_[li][pmode].gf) ||
                  ggml_gallocr_get_buffer_size(pre_moe_galloc_, 0) != pre_moe_buf_size_)) ||
                ggml_backend_graph_compute_async(gpu_backend_, post_pre_[li][pmode].gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "gpu post_pre compute failed");
            }
            const uint64_t td0 = tp ? now_us_se() : 0;
            ggml_backend_tensor_get_async(gpu_backend_, io_d2h_pkt_, h_d2h_pkt_, 0, d2h_pkt_bytes_);
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
            if (tp) {
                const uint64_t sync_dt = now_us_se() - td0;
                timers_.join_h2d_launch_us += td0 - tj0;
                timers_.act_d2h_us         += sync_dt;
                if (n_miss == 0 && branch_gf && pre_only_ema_us_ > 0.0) {
                    const double est = std::max(0.0, static_cast<double>(sync_dt) - pre_only_ema_us_);
                    branch_no_cpu_ema_us_ = (branch_no_cpu_ema_us_ <= 0.0)
                        ? est : (0.85 * branch_no_cpu_ema_us_ + 0.15 * est);
                }
                if (overlap_cpu_gpu_ && n_miss > 0 && branch_gf) {
                    timers_.overlap_eff_den_us += static_cast<double>(tcpu_dt);
                    if (branch_no_cpu_ema_us_ > 0.0) {
                        timers_.overlap_eff_num_us += std::min(static_cast<double>(tcpu_dt), branch_no_cpu_ema_us_);
                    }
                }
            }
        } else {
            if ((!static_graphs_prebound_ &&
                 (!ggml_gallocr_alloc_graph(static_gpu_galloc_, post_lm_[pmode].gf) ||
                  ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0) != static_gpu_buf_size_)) ||
                ggml_backend_graph_compute_async(gpu_backend_, post_lm_[pmode].gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "gpu post_lm compute failed");
            }
            if (logits_host_out) {
                ggml_backend_tensor_get_async(gpu_backend_, io_logits_, logits_host_out, 0,
                                              static_cast<size_t>(n_vocab_) * sizeof(float));
            }
            if (want_gpu_argmax) {
                ggml_backend_tensor_get_async(gpu_backend_, io_argmax_, h_argmax_, 0, sizeof(int32_t));
                ggml_backend_tensor_get_async(gpu_backend_, io_logits_sum_, h_logits_sum_, 0, sizeof(float));
            }
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
            if (tp) {
                const uint64_t tnow = now_us_se();
                timers_.lm_head_sync_us += tnow - tj0;
                if (overlap_cpu_gpu_ && n_miss > 0 && branch_gf) {
                    timers_.overlap_eff_den_us += static_cast<double>(tcpu_dt);
                    if (branch_no_cpu_ema_us_ > 0.0) {
                        timers_.overlap_eff_num_us += std::min(static_cast<double>(tcpu_dt), branch_no_cpu_ema_us_);
                    }
                }
            }
        }
    }

    timers_.sync_calls += step_syncs;
    if (!rebuilt_step) { timers_.step_reuses++; }
    if (tp) {
        timers_.total_decode_us += now_us_se() - t_step0;
        timers_.eval_tokens++;
    }
    res.sync_calls = step_syncs; res.ok = true;
    if (want_gpu_argmax) { res.argmax_token = *h_argmax_; res.logits_sum = *h_logits_sum_; }
    return res;
}

} // namespace zwaan::native
