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
    for (auto & sg : pre_moe_) { free_sg(sg.ctx, sg.gf); }
    pre_moe_.clear();
    built_n_kv_ = 0;
    built_kv_tag_ = nullptr;
}

void MoESplitDecodeExecutor::free_static_subgraphs() {
    for (auto & sg : shared_ffn_)  { free_sg(sg.ctx, sg.gf); }
    for (auto & sg : hit_experts_) { free_sg(sg.ctx, sg.gf); }
    for (auto & row : post_moe_)   { for (auto & sg : row) { free_sg(sg.ctx, sg.gf); } }
    for (auto & row : cpu_miss_)   { for (auto & sg : row) { free_sg(sg.ctx, sg.gf); } }
    shared_ffn_.clear();
    hit_experts_.clear();
    post_moe_.clear();
    cpu_miss_.clear();
    free_sg(lm_head_.ctx, lm_head_.gf);
    built_arena_gen_ = 0;
}

void MoESplitDecodeExecutor::free_io_buffers() {
    if (pre_moe_galloc_)    { ggml_gallocr_free(pre_moe_galloc_);    pre_moe_galloc_ = nullptr; }
    if (static_gpu_galloc_) { ggml_gallocr_free(static_gpu_galloc_); static_gpu_galloc_ = nullptr; }
    if (cpu_galloc_)        { ggml_gallocr_free(cpu_galloc_);        cpu_galloc_ = nullptr; }
    pre_moe_buf_size_ = 0;
    static_gpu_buf_size_ = 0;
    if (io_ctx_) { ggml_free(io_ctx_); io_ctx_ = nullptr; }
    if (io_buf_) { ggml_backend_buffer_free(io_buf_); io_buf_ = nullptr; }
    io_h_state_ = io_ffn_inp_ = io_moe_in_ = io_topk_ = io_weights_ = nullptr;
    io_mlp_out_ = io_hit_sum_ = io_miss_sum_ = io_pos_ = io_kv_idx_ = nullptr;
    io_mask_ = io_mask_swa_ = io_logits_ = io_argmax_ = io_logits_sum_ = nullptr;
    io_hit_slots_.clear(); io_hit_weights_.clear();
    if (cpu_io_ctx_) { ggml_free(cpu_io_ctx_); cpu_io_ctx_ = nullptr; }
    if (cpu_io_buf_) { ggml_backend_buffer_free(cpu_io_buf_); cpu_io_buf_ = nullptr; }
    c_moe_in_ = c_miss_sum_ = nullptr;
    c_miss_ids_.clear(); c_miss_weights_.clear();
    if (pin_buf_) { ggml_backend_buffer_free(pin_buf_); pin_buf_ = nullptr; }
    pin_base_ = nullptr;
    pin_fallback_.clear(); pin_fallback_.shrink_to_fit();
    h_embd_ = h_moe_in_ = h_weights_ = h_hit_weights_ = h_miss_sum_ = h_logits_sum_ = nullptr;
    h_topk_ = h_hit_slots_ = h_pos_ = h_argmax_ = nullptr; h_kv_idx_ = nullptr;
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
           cpu_io_buf_ != nullptr || pin_buf_ != nullptr ||
           !pre_moe_.empty() || !shared_ffn_.empty() ||
           !hit_experts_.empty() || !post_moe_.empty() ||
           !cpu_miss_.empty() || lm_head_.ctx != nullptr;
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
}

uint64_t MoESplitDecodeExecutor::io_vram_bytes() const {
    uint64_t total = 0;
    if (io_buf_) { total += static_cast<uint64_t>(ggml_backend_buffer_get_size(io_buf_)); }
    if (static_gpu_galloc_) { total += static_cast<uint64_t>(ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0)); }
    if (pre_moe_galloc_)    { total += static_cast<uint64_t>(ggml_gallocr_get_buffer_size(pre_moe_galloc_, 0)); }
    return total;
}

bool MoESplitDecodeExecutor::reserve_and_bind_group(
        ggml_gallocr_t                     galloc,
        ggml_backend_buffer_type_t         buft,
        const std::vector<ggml_cgraph *> & graphs,
        size_t &                           out_buf_size) {
    out_buf_size = 0;
    if (!galloc || !buft || graphs.empty()) { return false; }
    ggml_gallocr_t probe = ggml_gallocr_new(buft);
    if (!probe) { return false; }
    ggml_cgraph * max_gf = nullptr;
    size_t max_sz = 0;
    for (ggml_cgraph * gf : graphs) {
        if (!gf) { continue; }
        size_t sz = 0;
        ggml_gallocr_reserve_n_size(probe, gf, nullptr, nullptr, &sz);
        if (!max_gf || sz > max_sz) {
            max_sz = sz;
            max_gf = gf;
        }
    }
    ggml_gallocr_free(probe);
    if (!max_gf) { return false; }
    if (!ggml_gallocr_reserve(galloc, max_gf)) { return false; }
    const size_t reserved_sz = ggml_gallocr_get_buffer_size(galloc, 0);
    for (ggml_cgraph * gf : graphs) {
        if (!gf) { continue; }
        if (!ggml_gallocr_alloc_graph(galloc, gf)) { return false; }
        if (ggml_gallocr_get_buffer_size(galloc, 0) != reserved_sz) {
            out_buf_size = ggml_gallocr_get_buffer_size(galloc, 0);
            return false;
        }
    }
    out_buf_size = reserved_sz;
    return true;
}

bool MoESplitDecodeExecutor::init(
        const NativeWeightModel & model,
        ExpertCache &             cache,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            gpu_backend,
        ggml_backend_t            cpu_backend,
        bool                      use_flash_attn,
        bool                      overlap_cpu_gpu,
        std::string *             err_out) {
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
    // Every layer must have non-expert weights on GPU with supported split-QKV attention & MoE layout.
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = model.layers()[static_cast<size_t>(il)];
        if (!lw.on_gpu || !lw.wq || !lw.wo ||
            lw.wqkv || lw.wqkv_z || lw.wqkv_gate || lw.ssm_in ||
            lw.per_layer_inp_gate || lw.per_layer_proj ||
            !lw.ffn_gate_inp || !lw.ffn_down_exps ||
            (!lw.ffn_gate_up_exps && (!lw.ffn_gate_exps || !lw.ffn_up_exps))) {
            if (err_out) { *err_out = "split executor unsupported layer tensor layout (requires split Q/O and uniform GPU non-expert weights)"; }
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
    // Keep persistent mask tensor compact: capped at 4096 KV rows (larger n_kv falls back cleanly to eval_ubatch).
    max_mask_nkv_    = 4096;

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
    if (ready_ && built_arena_gen_ == cache_->arena_generation()) { return true; }
    const uint64_t cur_gen = cache_->arena_generation();
    if (has_failed_arena_gen_ && failed_arena_gen_ == cur_gen) {
        if (err_out) { *err_out = "split-exec static subgraph build previously failed for this arena generation"; }
        return false;
    }
    release_buffers();

    // 1. Allocate persistent GPU IO buffer (~1.5 MiB total for Gemma-4-26B).
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    const size_t io_meta = ggml_tensor_overhead() * static_cast<size_t>(32 + 2 * n_used_) + 2048;
    io_ctx_ = ggml_init({io_meta, nullptr, true});
    if (!io_ctx_) { release_buffers(); return false; }

    const ggml_type mask_t = use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
    io_h_state_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_ffn_inp_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_moe_in_     = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_topk_       = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_I32, n_used_, 1);
    io_weights_    = ggml_new_tensor_3d(io_ctx_, GGML_TYPE_F32, 1, n_used_, 1);
    io_mlp_out_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_hit_sum_    = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_miss_sum_   = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    io_pos_        = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, 1);
    io_kv_idx_     = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I64, 1);
    if (has_global_l_) { io_mask_ = ggml_new_tensor_4d(io_ctx_, mask_t, max_mask_nkv_, 1, 1, 1); }
    if (has_swa_l_)    { io_mask_swa_ = ggml_new_tensor_4d(io_ctx_, mask_t, max_mask_nkv_, 1, 1, 1); }
    io_logits_     = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_F32, n_vocab_, 1);
    io_argmax_     = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, 1);
    io_logits_sum_ = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_F32, 1);
    io_hit_slots_.assign(static_cast<size_t>(n_used_) + 1, nullptr);
    io_hit_weights_.assign(static_cast<size_t>(n_used_) + 1, nullptr);
    for (int32_t h = 1; h <= n_used_; ++h) {
        io_hit_slots_[static_cast<size_t>(h)]   = ggml_new_tensor_2d(io_ctx_, GGML_TYPE_I32, h, 1);
        io_hit_weights_[static_cast<size_t>(h)] = ggml_new_tensor_3d(io_ctx_, GGML_TYPE_F32, 1, h, 1);
    }
    io_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(io_ctx_, gpu_buft);
    if (!io_buf_) {
        if (err_out) { *err_out = "failed allocating split-exec GPU IO buffer"; }
        release_buffers();
        has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen;
        return false;
    }

    // 2. Allocate pinned host staging buffer.
    const size_t embd_b = align_up_sz(static_cast<size_t>(n_embd_) * sizeof(float), 64);
    const size_t k_b    = align_up_sz(static_cast<size_t>(n_used_) * sizeof(float), 64);
    const size_t pin_sz = align_up_sz(embd_b * 3 + k_b * 4 + 256, 4096);
    ggml_backend_buffer_type_t host_buft = zwaan_backend_host_buffer_type(gpu_dev_);
    if (host_buft) {
        pin_buf_ = ggml_backend_buft_alloc_buffer(host_buft, pin_sz);
        if (pin_buf_) { pin_base_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pin_buf_)); }
    }
    if (!pin_base_) { pin_fallback_.resize(pin_sz); pin_base_ = pin_fallback_.data(); }
    size_t po = 0;
    h_embd_        = reinterpret_cast<float *>(pin_base_ + po);   po += embd_b;
    h_moe_in_      = reinterpret_cast<float *>(pin_base_ + po);   po += embd_b;
    h_miss_sum_    = reinterpret_cast<float *>(pin_base_ + po);   po += embd_b;
    h_topk_        = reinterpret_cast<int32_t *>(pin_base_ + po); po += k_b;
    h_weights_     = reinterpret_cast<float *>(pin_base_ + po);   po += k_b;
    h_hit_slots_   = reinterpret_cast<int32_t *>(pin_base_ + po); po += k_b;
    h_hit_weights_ = reinterpret_cast<float *>(pin_base_ + po);   po += k_b;
    h_pos_         = reinterpret_cast<int32_t *>(pin_base_ + po); po += 64;
    h_kv_idx_      = reinterpret_cast<int64_t *>(pin_base_ + po); po += 64;
    h_argmax_      = reinterpret_cast<int32_t *>(pin_base_ + po); po += 64;
    h_logits_sum_  = reinterpret_cast<float *>(pin_base_ + po);   po += 64;

    // 3. Allocate CPU IO context for cpu_miss[il][m].
    const size_t cpu_meta = ggml_tensor_overhead() * static_cast<size_t>(8 + 2 * n_used_) + 1024;
    cpu_io_ctx_ = ggml_init({cpu_meta, nullptr, true});
    if (!cpu_io_ctx_) { release_buffers(); has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; return false; }
    c_moe_in_   = ggml_new_tensor_2d(cpu_io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    c_miss_sum_ = ggml_new_tensor_2d(cpu_io_ctx_, GGML_TYPE_F32, n_embd_, 1);
    c_miss_ids_.assign(static_cast<size_t>(n_used_) + 1, nullptr);
    c_miss_weights_.assign(static_cast<size_t>(n_used_) + 1, nullptr);
    for (int32_t m = 1; m <= n_used_; ++m) {
        c_miss_ids_[static_cast<size_t>(m)]     = ggml_new_tensor_2d(cpu_io_ctx_, GGML_TYPE_I32, m, 1);
        c_miss_weights_[static_cast<size_t>(m)] = ggml_new_tensor_3d(cpu_io_ctx_, GGML_TYPE_F32, 1, m, 1);
    }
    cpu_io_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(cpu_io_ctx_, ggml_backend_cpu_buffer_type());
    if (!cpu_io_buf_) { release_buffers(); has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; return false; }

    // 4. Isolated transient scratch allocators (pre_moe_ vs static GPU vs CPU miss).
    pre_moe_galloc_    = ggml_gallocr_new(gpu_buft);
    static_gpu_galloc_ = ggml_gallocr_new(gpu_buft);
    cpu_galloc_        = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!pre_moe_galloc_ || !static_gpu_galloc_ || !cpu_galloc_) {
        release_buffers(); has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; return false;
    }

    if (!build_static_subgraphs()) {
        if (err_out) { *err_out = "failed building split-exec static subgraphs"; }
        release_buffers();
        has_failed_arena_gen_ = true;
        failed_arena_gen_ = cur_gen;
        return false;
    }
    has_failed_arena_gen_ = false;
    failed_arena_gen_ = 0;
    ready_ = true;
    return true;
}

bool MoESplitDecodeExecutor::build_static_subgraphs() {
    if (fail_next_static_rebuild_.exchange(false, std::memory_order_acq_rel)) {
        free_static_subgraphs();
        return false;
    }
    if (!cache_ || !cache_->active() || !gpu_dev_) { return false; }
    const auto arena = cache_->arena();
    if (!arena.down || (arena.fused ? !arena.gate_up : (!arena.gate || !arena.up))) {
        return false;
    }
    const auto & arch = model_->arch();
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();

    for (int attempt = 0; attempt < 2; ++attempt) {
        free_static_subgraphs();
        std::vector<ggml_cgraph *> static_gpu_gfs;
        std::vector<ggml_cgraph *> cpu_gfs;

        // A. shared_ffn_[il] (Gemma4 parallel dense FFN OR standard MoE shared expert)
        shared_ffn_.resize(static_cast<size_t>(n_layers_));
        for (int32_t il = 0; il < n_layers_; ++il) {
            const auto & lw = model_->layers()[static_cast<size_t>(il)];
            const bool has_g4 = is_gemma4_moe_ && lw.ffn_gate && lw.ffn_up && lw.ffn_down;
            const bool has_sh = !is_gemma4_moe_ && lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp;
            if (!has_g4 && !has_sh) { continue; }
            const size_t meta = ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false) + 4096;
            ggml_context * ctx = ggml_init({meta, nullptr, true});
            if (!ctx) { free_static_subgraphs(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
            ggml_tensor * mlp = nullptr;
            if (has_g4) {
                mlp = ops::build_norm(ctx, io_ffn_inp_, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps);
                mlp = ops::build_dense_ffn(ctx, mlp, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, arch.ffn_act, il);
                mlp = ops::build_norm(ctx, mlp, lw.ffn_post_norm_1, nullptr, arch.norm_kind, arch.norm_eps);
            } else {
                mlp = ops::build_dense_ffn(ctx, io_moe_in_, lw.ffn_gate_shexp, nullptr, lw.ffn_up_shexp, nullptr, lw.ffn_down_shexp, nullptr, arch.ffn_act, il);
                if (lw.ffn_gate_inp_shexp) {
                    ggml_tensor * sg = ggml_sigmoid(ctx, ggml_mul_mat(ctx, lw.ffn_gate_inp_shexp, io_moe_in_));
                    mlp = ggml_mul(ctx, mlp, sg);
                }
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, mlp, io_mlp_out_));
            shared_ffn_[static_cast<size_t>(il)] = {ctx, gf};
            static_gpu_gfs.push_back(gf);
        }

        // B. hit_experts_[h] (h = 1..n_used) — SHARED across all layers for max CUDA Graph reuse!
        hit_experts_.resize(static_cast<size_t>(n_used_) + 1);
        for (int32_t h = 1; h <= n_used_; ++h) {
            const size_t cap = static_cast<size_t>(48 + h * 4);
            const size_t meta = ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096;
            ggml_context * ctx = ggml_init({meta, nullptr, true});
            if (!ctx) { free_static_subgraphs(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            ggml_tensor * cur3 = ggml_reshape_3d(ctx, io_moe_in_, n_embd_, 1, 1);
            ggml_tensor * ids  = io_hit_slots_[static_cast<size_t>(h)];
            ggml_tensor * gate = nullptr, * up = nullptr;
            if (arena.fused) {
                ggml_tensor * gu = ggml_mul_mat_id(ctx, arena.gate_up, cur3, ids);
                const int64_t n_ff = gu->ne[0] / 2;
                gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                up   = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
            } else {
                gate = ggml_mul_mat_id(ctx, arena.gate, cur3, ids);
                up   = ggml_mul_mat_id(ctx, arena.up,   cur3, ids);
            }
            ggml_tensor * act = ops::build_gated_activation(ctx, gate, up, arch.ffn_act);
            ggml_tensor * down = arena.down_scale
                ? ggml_mul_mat_id_ext(ctx, arena.down, act, ids, arena.down_scale, nullptr)
                : ggml_mul_mat_id(ctx, arena.down, act, ids);
            down = ggml_mul(ctx, down, io_hit_weights_[static_cast<size_t>(h)]);
            ggml_tensor * out = ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], 0);
            for (int32_t j = 1; j < h; ++j) {
                out = ggml_add(ctx, out, ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], static_cast<size_t>(j) * down->nb[1]));
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, out, io_hit_sum_));
            hit_experts_[static_cast<size_t>(h)] = {ctx, gf};
            static_gpu_gfs.push_back(gf);
        }

        // C. cpu_miss_[il][m] (m = 1..n_used) — executes directly on CPU_REPACK or mmap tensors!
        cpu_miss_.assign(static_cast<size_t>(n_layers_), std::vector<Subgraph>(static_cast<size_t>(n_used_) + 1));
        for (int32_t il = 0; il < n_layers_; ++il) {
            const auto & lw = model_->layers()[static_cast<size_t>(il)];
            for (int32_t m = 1; m <= n_used_; ++m) {
                const size_t cap = static_cast<size_t>(48 + m * 4);
                const size_t meta = ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 4096;
                ggml_context * ctx = ggml_init({meta, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
                ggml_tensor * cur3 = ggml_reshape_3d(ctx, c_moe_in_, n_embd_, 1, 1);
                ggml_tensor * ids  = c_miss_ids_[static_cast<size_t>(m)];
                ggml_tensor * gate = nullptr, * up = nullptr;
                if (lw.ffn_gate_up_exps) {
                    ggml_tensor * gu = ggml_mul_mat_id(ctx, lw.ffn_gate_up_exps, cur3, ids);
                    const int64_t n_ff = gu->ne[0] / 2;
                    gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                    up   = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
                } else {
                    gate = ggml_mul_mat_id(ctx, lw.ffn_gate_exps, cur3, ids);
                    up   = ggml_mul_mat_id(ctx, lw.ffn_up_exps,   cur3, ids);
                }
                ggml_tensor * act = ops::build_gated_activation(ctx, gate, up, arch.ffn_act);
                ggml_tensor * down = lw.ffn_down_exps_s
                    ? ggml_mul_mat_id_ext(ctx, lw.ffn_down_exps, act, ids, lw.ffn_down_exps_s, nullptr)
                    : ggml_mul_mat_id(ctx, lw.ffn_down_exps, act, ids);
                down = ggml_mul(ctx, down, c_miss_weights_[static_cast<size_t>(m)]);
                ggml_tensor * out = ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], 0);
                for (int32_t j = 1; j < m; ++j) {
                    out = ggml_add(ctx, out, ggml_view_2d(ctx, down, n_embd_, 1, down->nb[2], static_cast<size_t>(j) * down->nb[1]));
                }
                ggml_build_forward_expand(gf, ggml_cpy(ctx, out, c_miss_sum_));
                cpu_miss_[static_cast<size_t>(il)][static_cast<size_t>(m)] = {ctx, gf};
                cpu_gfs.push_back(gf);
            }
        }

        // D. post_moe_[il][mode]: 0=miss_only, 1=hit_only, 2=both
        post_moe_.assign(static_cast<size_t>(n_layers_), std::vector<Subgraph>(3));
        for (int32_t il = 0; il < n_layers_; ++il) {
            const auto & lw = model_->layers()[static_cast<size_t>(il)];
            const bool has_mlp = (shared_ffn_[static_cast<size_t>(il)].gf != nullptr);
            for (int mode = 0; mode < 3; ++mode) {
                const size_t meta = ggml_tensor_overhead() * 48 + ggml_graph_overhead_custom(48, false) + 2048;
                ggml_context * ctx = ggml_init({meta, nullptr, true});
                if (!ctx) { free_static_subgraphs(); return false; }
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, 48, false);
                ggml_tensor * moe = (mode == 0) ? io_miss_sum_
                                  : (mode == 1) ? io_hit_sum_
                                                : ggml_add(ctx, io_hit_sum_, io_miss_sum_);
                ggml_tensor * cur = nullptr;
                if (is_gemma4_moe_) {
                    moe = ops::build_norm(ctx, moe, lw.ffn_post_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
                    cur = ggml_add(ctx, io_mlp_out_, moe);
                } else {
                    cur = has_mlp ? ggml_add(ctx, moe, io_mlp_out_) : moe;
                }
                if (lw.ffn_post_norm) {
                    cur = ops::build_norm(ctx, cur, lw.ffn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
                }
                ggml_tensor * h_next = ggml_add(ctx, cur, io_ffn_inp_);
                if (lw.layer_out_scale) {
                    h_next = ggml_mul(ctx, h_next, lw.layer_out_scale);
                }
                ggml_build_forward_expand(gf, ggml_cpy(ctx, h_next, io_h_state_));
                post_moe_[static_cast<size_t>(il)][static_cast<size_t>(mode)] = {ctx, gf};
                static_gpu_gfs.push_back(gf);
            }
        }

        // E. lm_head_ (final norm + output + optional softcap + GPU greedy argmax + finite guard)
        {
            const size_t meta = ggml_tensor_overhead() * 48 + ggml_graph_overhead_custom(48, false) + 2048;
            ggml_context * ctx = ggml_init({meta, nullptr, true});
            if (!ctx) { free_static_subgraphs(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 48, false);
            ggml_tensor * hn = ops::build_norm(ctx, io_h_state_, model_->output_norm(), nullptr, arch.norm_kind, arch.norm_eps);
            ggml_tensor * lg = ggml_mul_mat(ctx, model_->output(), hn);
            if (model_->output_b()) { lg = ggml_add(ctx, lg, model_->output_b()); }
            if (arch.final_logit_softcap > 0.0f) { lg = ops::build_softcap(ctx, lg, arch.final_logit_softcap); }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, lg, io_logits_));
            ggml_tensor * am = ggml_argmax(ctx, lg);
            ggml_tensor * sm = ggml_sum_rows(ctx, lg);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, am, io_argmax_));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, sm, io_logits_sum_));
            lm_head_ = {ctx, gf};
            static_gpu_gfs.push_back(gf);
        }

        size_t cpu_buf_sz = 0;
        const bool gpu_ok = reserve_and_bind_group(static_gpu_galloc_, gpu_buft, static_gpu_gfs, static_gpu_buf_size_);
        const bool cpu_ok = gpu_ok && reserve_and_bind_group(cpu_galloc_, cpu_buft, cpu_gfs, cpu_buf_sz);
        if (gpu_ok && cpu_ok) {
            built_arena_gen_ = cache_->arena_generation();
            return true;
        }
        // If reserve_and_bind_group grew a backing buffer during pre-bind, attempt 1 rebuilds fresh
        // contexts against the now-grown gallocr so zero tensor->data pointers can ever dangle.
    }
    free_static_subgraphs();
    return false;
}

bool MoESplitDecodeExecutor::rebuild_nkv_graphs(
        int32_t               n_kv,
        const NativeKvCache * kv_contig,
        const PagedKvCache *  kv_paged) {
    if (n_kv > max_mask_nkv_ || !gpu_dev_) {
        // Larger n_kv falls back cleanly to eval_ubatch.
        return false;
    }
    // Synchronize GPU before freeing old pre_moe_ contexts or potentially reallocating pre_moe_galloc_.
    if (gpu_backend_) {
        ggml_backend_synchronize(gpu_backend_);
    }
    const auto & arch = model_->arch();
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    ggml_tensor * k_rot = kv_paged ? kv_paged->k_rot() : kv_contig->k_rot();
    ggml_tensor * v_rot = kv_paged ? kv_paged->v_rot() : kv_contig->v_rot();

    for (int attempt = 0; attempt < 2; ++attempt) {
        free_nkv_graphs();
        pre_moe_.resize(static_cast<size_t>(n_layers_));
        std::vector<ggml_cgraph *> pre_gfs;
        pre_gfs.reserve(static_cast<size_t>(n_layers_));

        for (int32_t il = 0; il < n_layers_; ++il) {
            const auto & lw = model_->layers()[static_cast<size_t>(il)];
            const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                                arch.is_swa_layer[static_cast<size_t>(il)] != 0;
            const int64_t hd_k = arch.head_dim_k_at(il);
            const int64_t hd_v = arch.head_dim_v_at(il);
            const int64_t hkv_l = arch.head_kv_at(il);
            const int64_t rope_dim = (is_swa && arch.rope_dim_swa > 0) ? arch.rope_dim_swa : arch.rope_dim;
            const float rope_base = is_swa ? arch.rope_freq_base_swa : arch.rope_freq_base;
            const float attn_scale = (arch.attn_scale > 0.0f) ? arch.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd_k)));
            const float kq_scale = arch.prescale_q ? 1.0f : attn_scale;
            const bool has_kv_l = (lw.wk != nullptr);

            const size_t cap = 192;
            const size_t meta = ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 8192;
            ggml_context * ctx = ggml_init({meta, nullptr, true});
            if (!ctx) { free_nkv_graphs(); return false; }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);

            ggml_tensor * mask_src = is_swa ? io_mask_swa_ : io_mask_;
            ggml_tensor * mask_v = ggml_view_4d(ctx, mask_src, n_kv, 1, 1, 1,
                                                mask_src->nb[1], mask_src->nb[2], mask_src->nb[3], 0);
            ggml_tensor * inpSA = io_h_state_;
            ggml_tensor * cur = lw.attn_norm
                ? ops::build_norm(ctx, io_h_state_, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps)
                : io_h_state_;
            ggml_tensor * Qcur = ggml_mul_mat(ctx, lw.wq, cur);
            if (lw.bq) { Qcur = ggml_add(ctx, Qcur, lw.bq); }
            Qcur = ggml_reshape_3d(ctx, Qcur, hd_k, arch.n_head, 1);

            ggml_tensor * Kcur = nullptr, * Vcur = nullptr;
            if (has_kv_l) {
                Kcur = ggml_mul_mat(ctx, lw.wk, cur);
                if (lw.bk) { Kcur = ggml_add(ctx, Kcur, lw.bk); }
                Vcur = lw.wv ? ggml_mul_mat(ctx, lw.wv, cur) : Kcur;
                if (lw.bv) { Vcur = ggml_add(ctx, Vcur, lw.bv); }
                Kcur = ggml_reshape_3d(ctx, Kcur, hd_k, hkv_l, 1);
            }
            if (arch.use_qk_norm) {
                Qcur = ops::build_qk_norm(ctx, Qcur, lw.attn_q_norm, arch.norm_kind, arch.norm_eps, hd_k, arch.n_head, 1);
                if (has_kv_l) {
                    Kcur = ops::build_qk_norm(ctx, Kcur, lw.attn_k_norm, arch.norm_kind, arch.norm_eps, hd_k, hkv_l, 1);
                }
            }
            if (has_kv_l && arch.v_unscaled_rms_norm) {
                Vcur = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, Vcur, hd_v, hkv_l, 1), arch.norm_eps);
            }
            Qcur = ops::build_rope(ctx, Qcur, io_pos_, lw.rope_freqs, arch.rope_mode, rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
            if (has_kv_l) {
                Kcur = ops::build_rope(ctx, Kcur, io_pos_, lw.rope_freqs, arch.rope_mode, rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
            }
            if (arch.prescale_q) { Qcur = ggml_scale(ctx, Qcur, attn_scale); }
            if (k_rot) {
                Qcur = ops::apply_hadamard_rot(ctx, Qcur, k_rot);
                if (has_kv_l) { Kcur = ops::apply_hadamard_rot(ctx, Kcur, k_rot); }
            }
            if (has_kv_l) {
                if (v_rot) { Vcur = ops::apply_hadamard_rot(ctx, Vcur, v_rot); }
                ggml_tensor * kv_k = kv_paged ? kv_paged->k_layer(il, kv_paged->default_exec_tier()) : kv_contig->k_layer(il);
                ggml_tensor * kv_v = kv_paged ? kv_paged->v_layer(il, kv_paged->default_exec_tier()) : kv_contig->v_layer(il);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_k, ggml_view_2d(ctx, Kcur, hd_k * hkv_l, 1, Kcur->nb[2], 0), io_kv_idx_));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_v, ggml_reshape_2d(ctx, Vcur, hd_v * hkv_l, 1), io_kv_idx_));
            }

            ggml_tensor * q4 = ggml_view_4d(ctx, Qcur, Qcur->ne[0], Qcur->ne[1], 1, 1, Qcur->nb[1], Qcur->nb[2], Qcur->nb[2], 0);
            ggml_tensor * qp = ggml_permute(ctx, q4, 0, 2, 1, 3);
            ggml_tensor * kr = kv_paged ? kv_paged->build_k_read_view(ctx, il, kv_paged->default_exec_tier(), n_kv)
                                        : kv_contig->build_k_read_view(ctx, il, n_kv);
            ggml_tensor * vr = kv_paged ? kv_paged->build_v_read_view(ctx, il, kv_paged->default_exec_tier(), n_kv)
                                        : kv_contig->build_v_read_view(ctx, il, n_kv);
            ggml_tensor * kp = ggml_permute(ctx, kr, 0, 2, 1, 3);
            ggml_tensor * vp = ggml_permute(ctx, vr, 0, 2, 1, 3);
            if (use_flash_attn_) {
                cur = ggml_flash_attn_ext(ctx, qp, kp, vp, mask_v, kq_scale, 0.0f, arch.attn_logit_softcap);
                ggml_flash_attn_ext_set_n_kv_max(cur, 0);
                ggml_prec_set_acc(cur, GGML_PREC_F32);
                if (v_rot) { cur = ops::apply_hadamard_rot(ctx, cur, v_rot); }
                cur = ggml_reshape_2d(ctx, cur, hd_v * arch.n_head, 1);
            } else {
                ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);
                ggml_prec_set_acc(kq, GGML_PREC_F32);
                if (arch.attn_logit_softcap > 0.0f) {
                    kq = ops::build_softcap(ctx, ggml_scale(ctx, kq, kq_scale), arch.attn_logit_softcap);
                    kq = ggml_soft_max_ext(ctx, kq, mask_v, 1.0f, 0.0f);
                } else {
                    kq = ggml_soft_max_ext(ctx, kq, mask_v, kq_scale, 0.0f);
                }
                cur = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vp)), kq), 0, 2, 1, 3),
                                   hd_v * arch.n_head, 1);
            }
            cur = ggml_mul_mat(ctx, lw.wo, cur);
            if (lw.bo) { cur = ggml_add(ctx, cur, lw.bo); }
            if (lw.attn_post_norm) { cur = ops::build_norm(ctx, cur, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps); }
            ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ffn_inp, io_ffn_inp_));

            ggml_tensor * moe_in = nullptr;
            ggml_tensor * logits = nullptr;
            if (is_gemma4_moe_) {
                moe_in = ops::build_norm(ctx, ffn_inp, lw.ffn_pre_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
                ggml_tensor * r_in = ggml_rms_norm(ctx, ffn_inp, arch.norm_eps);
                r_in = ggml_scale(ctx, r_in, 1.0f / std::sqrt(static_cast<float>(arch.n_embd)));
                r_in = ggml_mul(ctx, r_in, lw.ffn_gate_inp_s);
                logits = ggml_mul_mat(ctx, lw.ffn_gate_inp, r_in);
            } else {
                moe_in = lw.ffn_norm ? ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps) : ffn_inp;
                logits = ggml_mul_mat(ctx, lw.ffn_gate_inp, moe_in);
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, moe_in, io_moe_in_));

            if (lw.ffn_gate_inp_b) { logits = ggml_add(ctx, logits, lw.ffn_gate_inp_b); }
            ggml_tensor * probs = nullptr;
            switch (arch.moe.gating) {
                case MoeGatingFunc::Softmax:       probs = ggml_soft_max(ctx, logits); break;
                case MoeGatingFunc::Sigmoid:       probs = ggml_sigmoid(ctx, logits); break;
                case MoeGatingFunc::SoftmaxWeight: probs = logits; break;
                case MoeGatingFunc::SqrtSoftplus:  probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits)); break;
            }
            ggml_tensor * sel = ggml_argsort_top_k(ctx, probs, n_used_);
            ggml_tensor * p3 = ggml_reshape_3d(ctx, probs, 1, arch.moe.n_expert, 1);
            ggml_tensor * w  = ggml_get_rows(ctx, p3, sel);
            if (arch.moe.gating == MoeGatingFunc::SoftmaxWeight) {
                w = ggml_reshape_3d(ctx, ggml_soft_max(ctx, ggml_reshape_2d(ctx, w, n_used_, 1)), 1, n_used_, 1);
            }
            if (arch.moe.norm_weights) {
                ggml_tensor * w2 = ggml_reshape_2d(ctx, w, n_used_, 1);
                ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
                w = ggml_reshape_3d(ctx, ggml_div(ctx, w2, ws), 1, n_used_, 1);
            }
            if (arch.moe.weights_scale != 0.0f && arch.moe.weights_scale != 1.0f) {
                w = ggml_scale(ctx, w, arch.moe.weights_scale);
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, sel, io_topk_));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, w, io_weights_));
            pre_moe_[static_cast<size_t>(il)] = {ctx, gf};
            pre_gfs.push_back(gf);
        }

        // Reserve and pre-bind pre_moe_galloc_ across ALL layers (SWA + Global) in isolation from
        // static_gpu_galloc_, guaranteeing zero cross-subgraph invalidation when n_kv grows!
        if (reserve_and_bind_group(pre_moe_galloc_, gpu_buft, pre_gfs, pre_moe_buf_size_)) {
            built_n_kv_ = n_kv;
            built_kv_tag_ = kv_paged ? static_cast<const void *>(kv_paged) : static_cast<const void *>(kv_contig);
            return true;
        }
    }
    free_nkv_graphs();
    return false;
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
    if (has_failed_arena_gen_ && failed_arena_gen_ == cur_arena_gen) {
        res.fallback_monolithic = true;
        res.error = "split-exec static subgraphs unavailable for current arena generation";
        return res;
    }
    if (built_arena_gen_ != cur_arena_gen) {
        ggml_backend_synchronize(gpu_backend_);
        step_syncs++;
        if (!build_static_subgraphs()) {
            has_failed_arena_gen_ = true;
            failed_arena_gen_ = cur_arena_gen;
            release_buffers();
            timers_.sync_calls += step_syncs;
            res.sync_calls = step_syncs;
            res.fallback_monolithic = true;
            res.error = "failed rebuilding split-exec static subgraphs after arena resize";
            return res;
        }
        has_failed_arena_gen_ = false;
        failed_arena_gen_ = 0;
    }
    const void * kv_tag = kv_paged ? static_cast<const void *>(kv_paged) : static_cast<const void *>(kv_contig);
    if (built_n_kv_ != n_kv || built_kv_tag_ != kv_tag) {
        if (!rebuild_nkv_graphs(n_kv, kv_contig, kv_paged)) {
            timers_.sync_calls += step_syncs;
            res.sync_calls = step_syncs;
            res.fallback_monolithic = true;
            res.error = "failed rebuilding split-exec n_kv graphs";
            return res;
        }
        step_syncs++; // rebuild_nkv_graphs synchronized gpu_backend_
    }
    const bool tp = time_phases_;
    const uint64_t t_step0 = tp ? now_us_se() : 0;
    bool gpu_submitted = false;
    bool kv_mutated = false;
    int32_t pending_hit_slots = 0;
    auto fail_step = [&](bool aborted, const char * msg) -> SplitDecodeStepResult {
        if (gpu_submitted && gpu_backend_) {
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
        }
        if (pending_hit_slots > 0) {
            cache_->release_acquired_slots(h_hit_slots_, pending_hit_slots, nullptr, step_id, /*gpu_work_submitted=*/false);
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

    // 1. Upload initial hidden state, position, kv slot, and causal masks.
    const size_t embd_bytes = static_cast<size_t>(n_embd_) * sizeof(float);
    std::memcpy(h_embd_, embd_host_f32, embd_bytes);
    *h_pos_ = pos_val;
    *h_kv_idx_ = kv_slot;
    gpu_submitted = true;
    ggml_backend_tensor_set_async(gpu_backend_, io_h_state_, h_embd_, 0, embd_bytes);
    ggml_backend_tensor_set_async(gpu_backend_, io_pos_, h_pos_, 0, sizeof(int32_t));
    ggml_backend_tensor_set_async(gpu_backend_, io_kv_idx_, h_kv_idx_, 0, sizeof(int64_t));
    if (has_global_l_ && mask_global && mask_global_bytes > 0) {
        ggml_backend_tensor_set_async(gpu_backend_, io_mask_, mask_global, 0, mask_global_bytes);
    }
    if (has_swa_l_ && mask_swa && mask_swa_bytes > 0) { ggml_backend_tensor_set_async(gpu_backend_, io_mask_swa_, mask_swa, 0, mask_swa_bytes); }
    if (tp) { timers_.embd_h2d_us += now_us_se() - t_step0; }

    cache_->begin_decode_step(step_id);
    int32_t miss_ids[32];
    float   miss_w[32];

    for (int32_t il = 0; il < n_layers_; ++il) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return fail_step(true, "split decode cancelled");
        }
        const size_t li = static_cast<size_t>(il);

        // 2a. Pre-MoE GPU attention + router + queue async D2H of cur_moe_in + topk + weights.
        const uint64_t tr0 = tp ? now_us_se() : 0;
        if (!ggml_gallocr_alloc_graph(pre_moe_galloc_, pre_moe_[li].gf) ||
            ggml_gallocr_get_buffer_size(pre_moe_galloc_, 0) != pre_moe_buf_size_) {
            return fail_step(false, "pre_moe gallocr invariant violated");
        }
        kv_mutated = true;
        if (ggml_backend_graph_compute_async(gpu_backend_, pre_moe_[li].gf) != GGML_STATUS_SUCCESS) {
            return fail_step(false, "gpu pre_moe compute failed");
        }
        const size_t k_sz = static_cast<size_t>(n_used_);
        const uint64_t td0 = tp ? now_us_se() : 0;
        ggml_backend_tensor_get_async(gpu_backend_, io_moe_in_,  h_moe_in_,  0, embd_bytes);
        ggml_backend_tensor_get_async(gpu_backend_, io_topk_,    h_topk_,    0, k_sz * sizeof(int32_t));
        ggml_backend_tensor_get_async(gpu_backend_, io_weights_, h_weights_, 0, k_sz * sizeof(float));
        ggml_backend_synchronize(gpu_backend_);
        step_syncs++;
        if (tp) {
            const uint64_t tnow = now_us_se();
            timers_.router_sync_us += td0 - tr0;
            timers_.act_d2h_us     += tnow - td0;
        }

        // 2b. O(k) partition into GPU cache hits (acquire refcount!) vs CPU misses.
        const uint64_t tp0 = tp ? now_us_se() : 0;
        int32_t n_hit = 0, n_miss = 0;
        for (int32_t j = 0; j < n_used_; ++j) {
            const int32_t eid = h_topk_[j];
            const float   w   = h_weights_[j];
            const int32_t slot = cache_->lookup_and_acquire(il, eid, true);
            if (slot >= 0) {
                h_hit_slots_[n_hit]   = slot;
                h_hit_weights_[n_hit] = w;
                n_hit++;
            } else {
                miss_ids[static_cast<size_t>(n_miss)] = eid;
                miss_w[static_cast<size_t>(n_miss)]   = w;
                n_miss++;
            }
        }
        pending_hit_slots = n_hit;
        if (routing_ring) {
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

        // 2c. Launch GPU shared FFN (+ hit_experts[n_hit] if any) asynchronously on gpu_backend_.
        const uint64_t tgl0 = tp ? now_us_se() : 0;
        if (shared_ffn_[li].gf) {
            if (!ggml_gallocr_alloc_graph(static_gpu_galloc_, shared_ffn_[li].gf) ||
                ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0) != static_gpu_buf_size_ ||
                ggml_backend_graph_compute_async(gpu_backend_, shared_ffn_[li].gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "gpu shared_ffn compute failed");
            }
            if (tp) { timers_.shared_ffn_launches++; }
        }
        if (n_hit > 0) {
            const size_t hs = static_cast<size_t>(n_hit);
            ggml_backend_tensor_set_async(gpu_backend_, io_hit_slots_[hs],   h_hit_slots_,   0, hs * sizeof(int32_t));
            ggml_backend_tensor_set_async(gpu_backend_, io_hit_weights_[hs], h_hit_weights_, 0, hs * sizeof(float));
            if (!ggml_gallocr_alloc_graph(static_gpu_galloc_, hit_experts_[hs].gf) ||
                ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0) != static_gpu_buf_size_ ||
                ggml_backend_graph_compute_async(gpu_backend_, hit_experts_[hs].gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "gpu hit_experts compute failed");
            }
            if (tp) { timers_.hit_launches++; }
        }
        if (fail_midstep_layer_.load(std::memory_order_acquire) == il &&
            fail_midstep_layer_.exchange(-1, std::memory_order_acq_rel) == il) {
            return fail_step(false, "injected mid-step failure");
        }
        const uint64_t tgl1 = tp ? now_us_se() : 0;
        if (tp) { timers_.gpu_branch_launch_us += tgl1 - tgl0; }

        // Phase B serial mode: sync GPU branch BEFORE starting CPU miss experts so hit gains are isolated.
        if (!overlap_cpu_gpu_ && (shared_ffn_[li].gf || n_hit > 0)) {
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
            if (tp) { timers_.gpu_branch_serial_us += now_us_se() - tgl1; }
        }

        // 2d. Execute CPU miss experts CONCURRENTLY with GPU branch (when overlap_cpu_gpu_ == true).
        const uint64_t tcpu0 = tp ? now_us_se() : 0;
        if (n_miss > 0) {
            const size_t ms = static_cast<size_t>(n_miss);
            std::memcpy(c_moe_in_->data, h_moe_in_, embd_bytes);
            std::memcpy(c_miss_ids_[ms]->data, miss_ids, ms * sizeof(int32_t));
            std::memcpy(c_miss_weights_[ms]->data, miss_w, ms * sizeof(float));
            if (!ggml_gallocr_alloc_graph(cpu_galloc_, cpu_miss_[li][ms].gf) ||
                ggml_backend_graph_compute(cpu_backend_, cpu_miss_[li][ms].gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "cpu miss_experts compute failed");
            }
            std::memcpy(h_miss_sum_, c_miss_sum_->data, embd_bytes);
            if (tp) { timers_.miss_launches++; }
        }
        const uint64_t tcpu_dt = tp ? (now_us_se() - tcpu0) : 0;
        if (tp) { timers_.cpu_miss_us += tcpu_dt; }

        // Record owned per-slot compute-stream use events (or null-event sync fallback) and release refcounts
        // BEFORE post_moe launches so promoter never overwrites an arena slot while GPU hit_experts reads it.
        if (pending_hit_slots > 0) {
            cache_->release_acquired_slots(h_hit_slots_, pending_hit_slots, nullptr, step_id, /*gpu_work_submitted=*/true);
            pending_hit_slots = 0;
        }
        cache_->observe_layer_decode(il, h_topk_, n_used_, n_hit, step_id);

        // 2e. Async H2D miss_sum + launch post_moe epilogue onto same GPU stream (zero extra CPU sync!).
        const uint64_t tj0 = tp ? now_us_se() : 0;
        if (n_miss > 0) {
            ggml_backend_tensor_set_async(gpu_backend_, io_miss_sum_, h_miss_sum_, 0, embd_bytes);
        }
        const size_t pmode = (n_hit == 0) ? 0u : ((n_miss == 0) ? 1u : 2u);
        if (!ggml_gallocr_alloc_graph(static_gpu_galloc_, post_moe_[li][pmode].gf) ||
            ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0) != static_gpu_buf_size_ ||
            ggml_backend_graph_compute_async(gpu_backend_, post_moe_[li][pmode].gf) != GGML_STATUS_SUCCESS) {
            return fail_step(false, "gpu post_moe compute failed");
        }
        if (tp) {
            timers_.join_h2d_launch_us += now_us_se() - tj0;
            if (overlap_cpu_gpu_ && n_miss > 0 && (n_hit > 0 || shared_ffn_[li].gf)) {
                timers_.overlap_eff_den_us += static_cast<double>(tcpu_dt);
            }
        }
    }

    // 3. Final norm + lm_head + greedy argmax + finite guard, sync ONCE.
    const uint64_t tlm0 = tp ? now_us_se() : 0;
    if (!ggml_gallocr_alloc_graph(static_gpu_galloc_, lm_head_.gf) ||
        ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0) != static_gpu_buf_size_ ||
        ggml_backend_graph_compute_async(gpu_backend_, lm_head_.gf) != GGML_STATUS_SUCCESS) {
        return fail_step(false, "gpu lm_head compute failed");
    }
    if (logits_host_out) { ggml_backend_tensor_get_async(gpu_backend_, io_logits_, logits_host_out, 0, static_cast<size_t>(n_vocab_) * sizeof(float)); }
    if (want_gpu_argmax) {
        ggml_backend_tensor_get_async(gpu_backend_, io_argmax_, h_argmax_, 0, sizeof(int32_t));
        ggml_backend_tensor_get_async(gpu_backend_, io_logits_sum_, h_logits_sum_, 0, sizeof(float));
    }
    ggml_backend_synchronize(gpu_backend_);
    step_syncs++;
    timers_.sync_calls += step_syncs;
    if (tp) {
        const uint64_t tnow = now_us_se();
        timers_.lm_head_sync_us += tnow - tlm0;
        timers_.total_decode_us += tnow - t_step0;
        timers_.eval_tokens++;
    }
    res.sync_calls = step_syncs; res.ok = true;
    if (want_gpu_argmax) { res.argmax_token = *h_argmax_; res.logits_sum = *h_logits_sum_; }
    return res;
}

} // namespace zwaan::native
