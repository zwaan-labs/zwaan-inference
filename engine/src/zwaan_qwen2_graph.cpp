// Zwaan Native Composable Transformer Compute Graph Builder (Z4.1).
// Zero llama.cpp dependencies (pure libggml compute substrate).
//
// Composes Qwen2, Llama (dense/MoE/SWA), Qwen3 (dense/MoE), Qwen2MoE, Gemma2/3 dense,
// OLMo2 dense, and OLMoE strictly from metadata-driven ModelArchDesc + reusable ops.

#include "zwaan_arch_ops.h"
#include "zwaan_hybrid_dispatch.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace zwaan::native {

void Qwen2Runner::pin_graph_inputs_to_gpu(const GraphHandles & gh) {
    if (!sched_ || !gpu_backend_ || !gh.host_embd) { return; }
    if (gh.inp_embd)     { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_embd,     gpu_backend_); }
    if (gh.inp_pos)      { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_pos,      gpu_backend_); }
// [Z10F-DENSE-BEGIN]
    if (gh.inp_attn_scale) { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_attn_scale, gpu_backend_); }
// [Z10F-DENSE-END]
    if (gh.inp_kv_idxs)  { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_kv_idxs,  gpu_backend_); }
    if (gh.inp_kv_idxs_swa) { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_kv_idxs_swa, gpu_backend_); }
    if (gh.inp_mask)     { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_mask,     gpu_backend_); }
    if (gh.inp_mask_swa) { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_mask_swa, gpu_backend_); }
    if (gh.inp_out_id)   { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_out_id,   gpu_backend_); }
    if (gh.inp_rs_read)  { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_rs_read,  gpu_backend_); }
    if (gh.inp_rs_write) { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_rs_write, gpu_backend_); }
    if (gh.qsa.pool_cells)    { ggml_backend_sched_set_tensor_backend(sched_, gh.qsa.pool_cells,    gpu_backend_); }
    if (gh.qsa.pool_idxs)     { ggml_backend_sched_set_tensor_backend(sched_, gh.qsa.pool_idxs,     gpu_backend_); }
    if (gh.qsa.pool_mask)     { ggml_backend_sched_set_tensor_backend(sched_, gh.qsa.pool_mask,     gpu_backend_); }
    if (gh.qsa.tail_idxs)     { ggml_backend_sched_set_tensor_backend(sched_, gh.qsa.tail_idxs,     gpu_backend_); }
    if (gh.qsa.new_pool_idxs) { ggml_backend_sched_set_tensor_backend(sched_, gh.qsa.new_pool_idxs, gpu_backend_); }
    if (gh.qsa.new_pool_rep)  { ggml_backend_sched_set_tensor_backend(sched_, gh.qsa.new_pool_rep,  gpu_backend_); }
    if (gh.qsa.new_pool_pos)  { ggml_backend_sched_set_tensor_backend(sched_, gh.qsa.new_pool_pos,  gpu_backend_); }
}

void Qwen2Runner::compute_qwen4_ple_rows_for_ubatch(
        const int32_t *        tokens,
        int32_t                n_tokens,
        int32_t                eff_n_seqs,
        const int32_t *        rs_read,
        std::vector<int32_t> & out_rows) const {
    const auto & arch = model_->arch();
    const int64_t n_prev = arch.ple_ngram.ngram_size - 1;
    const int32_t n_st = n_tokens / eff_n_seqs;
    std::vector<int32_t> prev(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_prev), -1);
    for (int32_t s = 0; s < eff_n_seqs; ++s) {
        const int32_t sid = rs_read ? rs_read[s] : 0;
        const auto hist = recr_.seq_tokens(sid);
        for (int32_t t = 0; t < n_st; ++t) {
            const int32_t idx_tok = s * n_st + t;
            for (int64_t k = 0; k < n_prev; ++k) {
                const int64_t back = n_prev - k;
                int32_t ptok = -1;
                if (t >= back) {
                    ptok = tokens[s * n_st + (t - static_cast<int32_t>(back))];
                } else {
                    const int64_t h_idx = static_cast<int64_t>(hist.size()) - (back - t);
                    if (h_idx >= 0) { ptok = hist[static_cast<size_t>(h_idx)]; }
                }
                prev[static_cast<size_t>(idx_tok) * static_cast<size_t>(n_prev) + static_cast<size_t>(k)] = ptok;
            }
        }
    }
    hybrid::compute_qwen4_ple_rows(arch.ple_ngram, tokens, prev.data(), n_tokens, out_rows);
}

bool Qwen2Runner::upload_ple_inputs(
        const GraphHandles & gh,
        const int32_t *      tokens,
        int32_t              n_tokens,
        int32_t              eff_n_seqs,
        const int32_t *      rs_read,
        bool                 is_prefill,
        std::string &        err_out) {
    auto set_ple_tensor = [&](ggml_tensor * t, const void * src, size_t nbytes, bool src_pinned) {
        if (!t || nbytes == 0) { return; }
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched_, t);
        if (be && be == gpu_backend_ && src_pinned) {
            ggml_backend_tensor_set_async(be, t, src, 0, nbytes);
        } else {
            ggml_backend_tensor_set(t, src, 0, nbytes);
        }
    };
    const auto & arch = model_->arch();
    auto dequant_ple_to_pinned = [&](size_t n_rows, std::string & err) -> bool {
        const ggml_tensor * pt = model_->per_layer_tok_embd();
        if (!pt || pt->ne[0] <= 0) { err = "invalid per_layer_tok_embd metadata"; return false; }
        const int64_t row_elems = pt->ne[0];
        const size_t f32_bytes = n_rows * static_cast<size_t>(row_elems) * sizeof(float);
        if (!pinned_ple_raw_.ensure_bytes(f32_bytes)) {
            err = "failed to allocate pinned PLE F32 staging buffer";
            return false;
        }
        if (pt->type == GGML_TYPE_F32) {
            std::memcpy(pinned_ple_raw_.data(), ple_raw_tmp_.data(), f32_bytes);
            return true;
        }
        const ggml_type_traits * tr = ggml_get_type_traits(pt->type);
        if (!tr || !tr->to_float) {
            err = std::string("missing CPU dequantizer for PLE type ") + ggml_type_name(pt->type);
            return false;
        }
        tr->to_float(ple_raw_tmp_.data(), pinned_ple_raw_.as<float>(),
                     static_cast<int64_t>(n_rows) * row_elems);
        return true;
    };
    if (arch.ple_ngram.enabled) {
        compute_qwen4_ple_rows_for_ubatch(tokens, n_tokens, eff_n_seqs, rs_read, ple_rows_scratch_);
        if (ple_storage_active_ && gh.inp_ple_raw) {
            const size_t raw_bytes = ple_rows_scratch_.size() * static_cast<size_t>(ple_table_.row_bytes());
            ple_raw_tmp_.resize(raw_bytes);
            if (!ple_table_.gather_batch_i32(ple_rows_scratch_.data(), ple_rows_scratch_.size(),
                                             ple_raw_tmp_.data(), raw_bytes, is_prefill, &err_out)) {
                return false;
            }
            if (!dequant_ple_to_pinned(ple_rows_scratch_.size(), err_out)) { return false; }
            set_ple_tensor(gh.inp_ple_raw, pinned_ple_raw_.data(),
                           ple_rows_scratch_.size() * static_cast<size_t>(model_->per_layer_tok_embd()->ne[0]) * sizeof(float),
                           pinned_ple_raw_.is_pinned());
            return true;
        }
        if (gh.inp_ple_rows) {
            const size_t pb = ple_rows_scratch_.size() * sizeof(int32_t);
            pinned_ple_rows_.ensure_bytes(pb);
            std::memcpy(pinned_ple_rows_.data(), ple_rows_scratch_.data(), pb);
            set_ple_tensor(gh.inp_ple_rows, pinned_ple_rows_.data(), pb,
                           pinned_ple_rows_.is_pinned());
            return true;
        }
        return true;
    }
    if (arch.ple_dim > 0 && ple_storage_active_ && gh.inp_ple_raw) {
        const size_t raw_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(ple_table_.row_bytes());
        ple_raw_tmp_.resize(raw_bytes);
        if (!ple_table_.gather_batch_i32(tokens, static_cast<size_t>(n_tokens),
                                         ple_raw_tmp_.data(), raw_bytes, is_prefill, &err_out)) {
            return false;
        }
        if (!dequant_ple_to_pinned(static_cast<size_t>(n_tokens), err_out)) { return false; }
        set_ple_tensor(gh.inp_ple_raw, pinned_ple_raw_.data(),
                       static_cast<size_t>(n_tokens) * static_cast<size_t>(model_->per_layer_tok_embd()->ne[0]) * sizeof(float),
                       pinned_ple_raw_.is_pinned());
        return true;
    }
    return true;
}

size_t Qwen2Runner::graph_bucket_slot(const GraphShapeKey & key) {
    const uint64_t now_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    for (size_t i = 0; i < graph_buckets_.size(); ++i) {
        if (graph_buckets_[i].key == key) {
            graph_buckets_[i].last_used_ns = now_ns;
            return i;
        }
    }
    if (graph_buckets_.size() < kGraphBucketSlots) {
        const size_t slot = graph_buckets_.size();
        graph_buckets_.push_back(GraphBucketSlot{key, now_ns});
        return slot;
    }
    // Prefer the least-recently-used slot so ggml-cuda's 10s graph sweep has likely evicted it.
    size_t lru = 0;
    for (size_t i = 1; i < graph_buckets_.size(); ++i) {
        if (graph_buckets_[i].last_used_ns < graph_buckets_[lru].last_used_ns) {
            lru = i;
        }
    }
    graph_buckets_[lru] = GraphBucketSlot{key, now_ns};
    graph_bucket_wraparounds_++;
    return lru;
}

bool Qwen2Runner::build_graph(
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        bool                         use_host_embd,
        bool                         use_gpu_argmax,
        GraphHandles &               out_h,
        int32_t                      n_seqs,
        const qsa::QsaKpoolPlan *    qsa_plan) {
    out_h = GraphHandles{};
    const auto & arch = model_->arch();
    const int32_t eff_n_seqs = is_hybrid_ ? std::max<int32_t>(1, n_seqs) : 1;
    const int32_t n_seq_tokens = is_hybrid_ ? (n_tokens / eff_n_seqs) : n_tokens;
    const size_t nodes_per_layer = arch.moe.enabled
        ? static_cast<size_t>((is_hybrid_ ? 260 : 160) + arch.moe.n_expert_used * 8)
        : (is_hybrid_ ? 240u : (arch.ple_dim > 0 ? 160u : 128u));
    const size_t graph_nodes_cap = std::max<size_t>(
        4096, static_cast<size_t>(arch.n_layers) * nodes_per_layer + 512);

    const bool has_qsa_plan = qsa_active_ && qsa_plan != nullptr;
    const bool qsa_f16_mask = use_flash_attn_ && qsa_use_li_op_;
    const int32_t qsa_kpool = has_qsa_plan ? static_cast<int32_t>(qsa_plan->kpool) : 0;
    const int32_t qsa_n_pool = has_qsa_plan ? static_cast<int32_t>(qsa_plan->n_pool) : 0;
    const int32_t qsa_n_new = has_qsa_plan ? static_cast<int32_t>(qsa_plan->n_new) : 0;
    const int32_t qsa_n_top_pool = (has_qsa_plan && qsa_kpool > 0)
        ? std::min<int32_t>(qsa_n_pool, static_cast<int32_t>(arch.indexer.top_k) / qsa_kpool)
        : 0;
    const uint8_t bflags = static_cast<uint8_t>(
        (use_host_embd ? 1u : 0u) |
        (use_gpu_argmax ? 2u : 0u) |
        (qsa_active_ ? 4u : 0u) |
        (cfg_.paged_kv ? 8u : 0u) |
        (has_qsa_plan ? 16u : 0u) |
        ((has_qsa_plan && qsa_f16_mask) ? 32u : 0u) |
        (ple_storage_active_ ? 64u : 0u));
    const size_t slot = graph_bucket_slot(GraphShapeKey{
        n_tokens, eff_n_seqs, n_kv, static_cast<int32_t>(out_ids.size()),
        qsa_n_pool, qsa_n_new, qsa_kpool, qsa_n_top_pool, bflags,
        current_glm_bucket_epoch(), current_kv_layout_fingerprint()});
    const size_t slot_off = slot * kGraphBucketStride;
    if (slot >= kGraphBucketSlots ||
        graph_meta_min_bytes_ > graph_meta_buf_.size() ||
        slot_off > graph_meta_buf_.size() - graph_meta_min_bytes_) {
        return false;
    }
    const size_t usable_sz = graph_meta_buf_.size() - slot_off;
    ggml_init_params gp{};
    gp.mem_size   = usable_sz;
    gp.mem_buffer = graph_meta_buf_.data() + slot_off;
    gp.no_alloc   = true;
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) { return false; }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes_cap, false);

    if (is_z10f_hybrid_) {
        std::vector<ggml_tensor *> k_layers, v_layers;
        if (has_kv_) {
            k_layers.resize(static_cast<size_t>(arch.n_layers), nullptr);
            v_layers.resize(static_cast<size_t>(arch.n_layers), nullptr);
            for (int64_t il = 0; il < arch.n_layers; ++il) {
                if (arch.kv_source_at(il) == -1) {
                    const int32_t li = static_cast<int32_t>(il);
                    k_layers[static_cast<size_t>(il)] = kv_k_layer(li);
                    v_layers[static_cast<size_t>(il)] = kv_v_layer(li);
                }
            }
        }
        Z10fHybridGraphInputs hi{};
        const int32_t n_st = n_tokens / eff_n_seqs;
        if (!build_z10f_hybrid_graph(ctx, gf, *model_, recr_, k_layers, v_layers,
                                     n_tokens, n_st, eff_n_seqs, n_kv, out_ids, hi)) {
            ggml_free(ctx);
            return false;
        }
        out_h = GraphHandles{};
        out_h.gctx = ctx; out_h.gf = gf;
        out_h.inp_tokens = hi.inp_tokens; out_h.inp_pos = hi.inp_pos;
        out_h.inp_kv_idxs = hi.inp_kv_idxs; out_h.inp_mask = hi.inp_mask;
        out_h.inp_mask_swa = hi.inp_mask_swa;
        out_h.inp_out_id = hi.inp_out_id; out_h.inp_rs_read = hi.inp_rs_read;
        out_h.inp_rs_write = hi.inp_rs_write; out_h.logits = hi.logits;
        out_h.dsub4 = hi.dsub4;
        out_h.n_tokens = n_tokens; out_h.n_seq_tokens = n_st;
        out_h.n_seqs = eff_n_seqs; out_h.n_kv = n_kv;
        out_h.n_outputs = hi.n_outputs; out_h.valid = true;
        tag_hidden_capture_nodes(ctx, gf, hi.layer0_inp, hi.pre_norm_final, nullptr, arch.n_embd, 0, out_h);
        return true;
    }

    // 1. Graph inputs (all position-dependent indices passed as graph inputs so decode graph is invariant).
    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * inp_embd   = nullptr;
    ggml_tensor * inpL       = nullptr;
    if (use_host_embd) {
        inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, arch.n_embd, n_tokens);
        ggml_set_name(inp_embd, "inp_embd");
        ggml_set_input(inp_embd);
        inpL = inp_embd;
    } else {
        inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(inp_tokens, "inp_tokens");
        ggml_set_input(inp_tokens);
    }

    const int32_t n_pos_per_embd = (arch.rope_mode == RopeMode::Imrope) ? 4 : 1;
    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(n_tokens) * n_pos_per_embd);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);
// [Z10F-DENSE-BEGIN]
    bool need_attn_temp_scale = false;
    if (arch.attn_temp_scale != 0.0f && arch.attn_temp_floor_scale > 0) {
        for (int64_t il_s = 0; il_s < arch.n_layers; ++il_s) {
            if (!arch.swa_chunked || !arch.use_rope_at(il_s)) {
                need_attn_temp_scale = true;
                break;
            }
        }
    }
    ggml_tensor * inp_attn_scale = nullptr;
    if (need_attn_temp_scale) {
        inp_attn_scale = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, n_tokens);
        ggml_set_name(inp_attn_scale, "inp_attn_scale");
        ggml_set_input(inp_attn_scale);
    }
// [Z10F-DENSE-END]

    ggml_tensor * inp_kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_name(inp_kv_idxs, "inp_kv_idxs");
    ggml_set_input(inp_kv_idxs);

    const bool swa_ring = !cfg_.paged_kv && kv_.is_swa_ring_active();
    const int32_t n_kv_swa = swa_ring ? std::min<int32_t>(n_kv, kv_.swa_kv_capacity()) : n_kv;
    ggml_tensor * inp_kv_idxs_swa = nullptr;
    if (swa_ring && arch.any_swa_layer) {
        inp_kv_idxs_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
        ggml_set_name(inp_kv_idxs_swa, "inp_kv_idxs_swa");
        ggml_set_input(inp_kv_idxs_swa);
    }

    const ggml_type mask_type = use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
    bool has_global_layer = false;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                            arch.is_swa_layer[static_cast<size_t>(il)] != 0;
        if (!is_swa) { has_global_layer = true; break; }
    }

    ggml_tensor * inp_mask = nullptr;
    if (has_global_layer) {
        inp_mask = ggml_new_tensor_4d(ctx, mask_type, n_kv, n_tokens, 1, 1);
        ggml_set_name(inp_mask, "KQ_mask");
        ggml_set_input(inp_mask);
        if (qsa_active_) {
            // Keep allocated even if every attention layer uses QSA sparse mask.
            ggml_build_forward_expand(gf, inp_mask);
        }
    }

    ggml_tensor * inp_mask_swa = nullptr;
    if (arch.any_swa_layer) {
        inp_mask_swa = ggml_new_tensor_4d(ctx, mask_type, n_kv_swa, n_tokens, 1, 1);
        ggml_set_name(inp_mask_swa, "KQ_mask_swa");
        ggml_set_input(inp_mask_swa);
    }

    const int32_t n_outputs = static_cast<int32_t>(out_ids.size());
    const bool slice_last_layer = (n_outputs > 0 && n_outputs < n_tokens);
    // Gemma 4 KV-shared layers (il >= n_layer_kv_from_start) never write KV cache,
    // so prune non-output rows before the first shared layer (matching llama.cpp gemma4.cpp:241-255).
    // Safely disabled when full-prompt logits are requested (n_outputs == n_tokens) or n_outputs == 0.
    bool cap_needs_last_rows = false;
    bool cap_want_resnorm = false;
    if (hidden_capture_enabled_) {
        for (int32_t lid : hidden_capture_layers_) {
            if (lid == static_cast<int32_t>(HiddenTapId::ResultNorm)) {
                cap_want_resnorm = true;
                cap_needs_last_rows = true;
            } else if (lid == static_cast<int32_t>(HiddenTapId::PreNormFinal) ||
                       lid == static_cast<int32_t>(HiddenTapId::HyperConnResidual) ||
                       lid == static_cast<int32_t>(arch.n_layers - 1)) {
                cap_needs_last_rows = true;
            }
        }
    }
    const bool slice_before_last = slice_last_layer && !cap_needs_last_rows;
    bool cap_needs_shared_rows = cap_needs_last_rows;
    if (!cap_needs_shared_rows && hidden_capture_enabled_) {
        for (int32_t lid : hidden_capture_layers_) {
            if (lid >= arch.n_layer_kv_from_start - 1) {
                cap_needs_shared_rows = true;
                break;
            }
        }
    }
    const bool prune_shared =
        (arch.kind == ArchKind::Gemma4Dense || arch.kind == ArchKind::Gemma4Moe) &&
        arch.n_layer_kv_from_start > 0 &&
        arch.n_layer_kv_from_start < arch.n_layers &&
        slice_last_layer &&
        !cap_needs_shared_rows;
    ggml_tensor * inp_out_id = nullptr;
    if (slice_last_layer) {
        inp_out_id = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_outputs);
        ggml_set_name(inp_out_id, "inp_out_ids");
        ggml_set_input(inp_out_id);
    }

    ggml_tensor * inp_rs_read  = nullptr;
    ggml_tensor * inp_rs_write = nullptr;
    ggml_tensor * inp_ple_rows = nullptr;
    ggml_tensor * inp_ple_raw  = nullptr;
    if (is_hybrid_) {
        inp_rs_read = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, eff_n_seqs);
        ggml_set_name(inp_rs_read, "inp_rs_read");
        ggml_set_input(inp_rs_read);
        inp_rs_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, eff_n_seqs);
        ggml_set_name(inp_rs_write, "inp_rs_write");
        ggml_set_input(inp_rs_write);
        if (arch.ple_ngram.enabled && !ple_storage_active_) {
            inp_ple_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, arch.ple_ngram.n_heads * n_tokens);
            ggml_set_name(inp_ple_rows, "inp_ple_rows");
            ggml_set_input(inp_ple_rows);
        }
    }
    qsa::QsaGraphInputs qsa_inp{};
    if (qsa_active_ && qsa_plan != nullptr) {
        qsa_inp = qsa::create_qsa_graph_inputs(
            ctx, gf,
            static_cast<int32_t>(qsa_plan->kpool),
            static_cast<int32_t>(arch.indexer.top_k),
            static_cast<int32_t>(qsa_plan->n_pool),
            static_cast<int32_t>(qsa_plan->n_new),
            n_kv,
            n_tokens,
            use_flash_attn_ && qsa_use_li_op_);
    }

    // 2. Token embedding lookup (+ optional embedding scale, learned pos_embd, and tok_norm).
    if (!use_host_embd) {
        inpL = ggml_get_rows(ctx, model_->tok_embd(), inp_tokens);
        if (arch.embd_scale != 1.0f) {
            inpL = ggml_scale(ctx, inpL, arch.embd_scale);
        }
        ggml_set_name(inpL, "inp_embd");
    }
// [Z10F-DENSE-BEGIN]
    if (arch.has_pos_embd && model_->pos_embd()) {
        ggml_tensor * pe = ggml_get_rows(ctx, model_->pos_embd(), inp_pos);
        inpL = ggml_add(ctx, inpL, pe);
        ggml_set_name(inpL, "inp_pos_embd");
    }
    if (arch.has_tok_norm && model_->tok_norm()) {
        inpL = ops::build_norm(ctx, inpL, model_->tok_norm(), model_->tok_norm_b(), arch.norm_kind, arch.norm_eps);
        ggml_set_name(inpL, "inp_tok_norm");
    } else if (arch.tok_norm_no_weight) {
        inpL = ops::build_norm(ctx, inpL, nullptr, nullptr, arch.norm_kind, arch.norm_eps);
        ggml_set_name(inpL, "embd_norm");
    }
// [Z10F-DENSE-END]

    // 2b. Optional Gemma 4 per-layer embeddings (PLE) lookup + projection.
    // Exact math from llama.cpp gemma4.cpp:198-225, 601-658.
    ggml_tensor * inp_per_layer = nullptr;
    if (arch.ple_dim > 0 && model_->per_layer_tok_embd() &&
        model_->per_layer_model_proj() && model_->per_layer_proj_norm()) {
        if (ple_storage_active_) {
            inp_ple_raw = ggml_new_tensor_2d(
                ctx, GGML_TYPE_F32, arch.ple_dim * arch.n_layers, n_tokens);
            ggml_set_name(inp_ple_raw, "inp_ple_raw");
            ggml_set_input(inp_ple_raw);
            inp_per_layer = inp_ple_raw;
        } else {
            if (!model_->per_layer_tok_embd()->data) { ggml_free(ctx); return false; }
            inp_per_layer = ggml_get_rows(ctx, model_->per_layer_tok_embd(), inp_tokens);
        }
        ggml_build_forward_expand(gf, inp_per_layer); // keep lookup/cast materialized ahead of layer loop

        const float ple_tok_scale = std::sqrt(static_cast<float>(arch.ple_dim)) / std::sqrt(2.0f);
        inp_per_layer = ggml_scale(ctx, inp_per_layer, ple_tok_scale);
        inp_per_layer = ggml_reshape_3d(ctx, inp_per_layer, arch.ple_dim, arch.n_layers, n_tokens);

        ggml_tensor * proj_norm_w = ggml_scale(ctx, model_->per_layer_proj_norm(), 1.0f / std::sqrt(2.0f));
        ggml_build_forward_expand(gf, proj_norm_w);

        ggml_tensor * ple_proj = ggml_mul_mat(ctx, model_->per_layer_model_proj(), inpL);
        ple_proj = ggml_reshape_3d(ctx, ple_proj, arch.ple_dim, arch.n_layers, n_tokens);
        const float proj_eps = arch.norm_eps * static_cast<float>(arch.n_embd);
        ple_proj = ggml_rms_norm(ctx, ple_proj, proj_eps);
        ple_proj = ggml_mul(ctx, ple_proj, proj_norm_w);
        ggml_set_name(ple_proj, "per_layer_proj");

        inp_per_layer = ggml_add(ctx, ple_proj, inp_per_layer);
        ggml_set_name(inp_per_layer, "inp_per_layer");
        inp_per_layer = ggml_permute(ctx, inp_per_layer, 0, 2, 1, 3); // [ple_dim, n_tokens, n_layers]
        // Z10B-22: consumer-aware adaptive PLE contiguity (STRICTLY DEFAULT OFF until A/B passes).
        // ZWAAN_PLE_CONT: unset/"0" -> off; "1" -> force ggml_cont; "auto" -> enable only when
        // inp_per_layer originates on GPU while at least one layer PLE consumer resides on CPU.
        const zwaan_internal_policy_v1_t ple_pol = zwaan_effective_policy();
        if (const char * ple_env = ple_pol.ple_cont; ple_env[0] != '\0') {
            bool do_ple_cont = false;
            if (std::strcmp(ple_env, "1") == 0) {
                do_ple_cont = true;
            } else if (std::strcmp(ple_env, "auto") == 0 && gpu_backend_ && model_->per_layer_model_proj()) {
                const bool proj_on_gpu = model_->per_layer_model_proj()->buffer &&
                                         !ggml_backend_buffer_is_host(model_->per_layer_model_proj()->buffer);
                if (proj_on_gpu) {
                    for (int64_t il_c = 0; il_c < arch.n_layers; ++il_c) {
                        const auto & lwc = model_->layers()[static_cast<size_t>(il_c)];
                        if (lwc.per_layer_inp_gate && lwc.per_layer_inp_gate->buffer &&
                            ggml_backend_buffer_is_host(lwc.per_layer_inp_gate->buffer)) {
                            do_ple_cont = true;
                            break;
                        }
                    }
                }
            }
            if (do_ple_cont) {
                inp_per_layer = ggml_cont(ctx, inp_per_layer);
            }
        }
    }

    // 3. Transformer blocks [0 .. n_layers - 1]
    ggml_tensor * res_hc = nullptr;
    ggml_tensor * ple_ngram_emb = nullptr;
    if (is_hybrid_ && arch.hc.enabled) {
        if (arch.ple_ngram.enabled && model_->per_layer_tok_embd()) {
            if (ple_storage_active_) {
                inp_ple_raw = ggml_new_tensor_2d(
                    ctx, GGML_TYPE_F32,
                    arch.ple_ngram.head_dim, arch.ple_ngram.n_heads * n_tokens);
                ggml_set_name(inp_ple_raw, "inp_ple_raw");
                ggml_set_input(inp_ple_raw);
                ple_ngram_emb = inp_ple_raw;
            } else if (inp_ple_rows) {
                if (!model_->per_layer_tok_embd()->data) { ggml_free(ctx); return false; }
                ple_ngram_emb = ggml_get_rows(ctx, model_->per_layer_tok_embd(), inp_ple_rows);
            }
            if (ple_ngram_emb) {
                if (model_->per_layer_tok_embd_scale()) {
                    ple_ngram_emb = ggml_mul(ctx, ple_ngram_emb, model_->per_layer_tok_embd_scale());
                }
                ple_ngram_emb = ggml_reshape_2d(ctx, ple_ngram_emb, arch.ple_ngram.head_dim * arch.ple_ngram.n_heads, n_tokens);
                ggml_build_forward_expand(gf, ple_ngram_emb);
            }
        }
        res_hc = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, inpL, arch.n_embd, 1, n_tokens),
                                arch.n_embd, arch.hc.count, n_tokens, 1);
        ggml_set_name(res_hc, "hc_init");
    }

    ggml_tensor * inp_layer0 = inpL;
    int32_t       cur_n_rows   = n_tokens;
    ggml_tensor * cur_pos      = inp_pos;
    ggml_tensor * cur_mask     = inp_mask;
    ggml_tensor * cur_mask_swa = inp_mask_swa;

    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = model_->layers()[static_cast<size_t>(il)];
        const int32_t layer_idx = static_cast<int32_t>(il);

        if (is_hybrid_) {
            const bool is_recr = arch.is_recurrent_at(il);
            if (arch.hc.enabled) {
                if (arch.is_ple_at(il) && ple_ngram_emb) {
                    res_hc = hybrid::build_ple_ngram_conv(
                        ctx, gf, ple_ngram_emb, res_hc, lw, arch,
                        recr_.ple_conv_layer(layer_idx), inp_rs_read, inp_rs_write,
                        n_seq_tokens, eff_n_seqs, layer_idx);
                }
                auto attn_mix = hybrid::build_hc_mix(
                    ctx, res_hc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                    lw.hc_attn_inject, lw.hc_attn_down_inj, arch.n_embd, arch.hc.count, arch.norm_eps, layer_idx);
                ggml_tensor * cur = attn_mix.mixed;
                ggml_build_forward_expand(gf, cur);
                if (is_recr) {
                    cur = hybrid::build_gated_delta_net_layer(
                        ctx, gf, cur, lw, arch, recr_.conv_layer(layer_idx), recr_.ssm_layer(layer_idx),
                        inp_rs_read, inp_rs_write, n_seq_tokens, eff_n_seqs, layer_idx);
                } else {
                    ggml_tensor * qsa_sel = nullptr;
                    if (qsa_active_ && qsa_plan != nullptr && lw.indexer_q_proj != nullptr) {
                        qsa_sel = qsa::build_qsa_sel_mask(
                            ctx, gf, cur, inp_pos, inp_kv_idxs, recr_.qsa_kpool_layer(layer_idx),
                            qsa_inp, lw, arch, use_flash_attn_, qsa_use_li_op_, qsa_use_topk_mask_op_,
                            n_tokens, layer_idx);
                    }
                    cur = hybrid::build_qwen_gated_attention(
                        ctx, gf, cur, lw, arch, inp_pos, inp_kv_idxs, inp_mask,
                        kv_k_layer(layer_idx), kv_v_layer(layer_idx),
                        kv_build_k_read_view(ctx, layer_idx, n_kv),
                        kv_build_v_read_view(ctx, layer_idx, n_kv),
                        kv_k_rot_at(layer_idx), kv_v_rot_at(layer_idx), use_flash_attn_, n_tokens, layer_idx, qsa_sel);
                }
                if (il == arch.n_layers - 1 && slice_before_last) {
                    cur = ggml_get_rows(ctx, cur, inp_out_id);
                    attn_mix.inject = ggml_get_rows(ctx, attn_mix.inject, inp_out_id);
                    res_hc = ggml_reshape_3d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, res_hc, arch.n_embd * arch.hc.count, res_hc->ne[2]), inp_out_id),
                                             arch.n_embd, arch.hc.count, n_outputs);
                }
                res_hc = hybrid::build_hc_combine(ctx, res_hc, cur, attn_mix.inject, arch.n_embd, arch.hc.count, layer_idx);

                auto ffn_mix = hybrid::build_hc_mix(
                    ctx, res_hc, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                    lw.hc_ffn_inject, lw.hc_ffn_down_inj, arch.n_embd, arch.hc.count, arch.norm_eps, layer_idx);
                cur = (lw.ffn_gate_inp != nullptr)
                    ? ops::build_moe_ffn(ctx, gf, ffn_mix.mixed, lw, arch.moe, arch.ffn_act, layer_idx)
                    : ops::build_dense_ffn(ctx, ffn_mix.mixed, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, arch.ffn_act, layer_idx);
                ops::set_indexed_name(cur, "ffn_out", layer_idx);
                res_hc = hybrid::build_hc_combine(ctx, res_hc, cur, ffn_mix.inject, arch.n_embd, arch.hc.count, layer_idx);
                ops::set_indexed_name(res_hc, "l_out", layer_idx);
            } else {
                ggml_tensor * inpSA = inpL;
                ggml_tensor * cur = ops::build_norm(ctx, inpL, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps);
                ops::set_indexed_name(cur, "attn_norm", layer_idx);
                ggml_build_forward_expand(gf, cur);
                if (is_recr) {
                    cur = hybrid::build_gated_delta_net_layer(
                        ctx, gf, cur, lw, arch, recr_.conv_layer(layer_idx), recr_.ssm_layer(layer_idx),
                        inp_rs_read, inp_rs_write, n_seq_tokens, eff_n_seqs, layer_idx);
                } else {
                    ggml_tensor * qsa_sel = nullptr;
                    if (qsa_active_ && qsa_plan != nullptr && lw.indexer_q_proj != nullptr) {
                        qsa_sel = qsa::build_qsa_sel_mask(
                            ctx, gf, cur, inp_pos, inp_kv_idxs, recr_.qsa_kpool_layer(layer_idx),
                            qsa_inp, lw, arch, use_flash_attn_, qsa_use_li_op_, qsa_use_topk_mask_op_,
                            n_tokens, layer_idx);
                    }
                    cur = hybrid::build_qwen_gated_attention(
                        ctx, gf, cur, lw, arch, inp_pos, inp_kv_idxs, inp_mask,
                        kv_k_layer(layer_idx), kv_v_layer(layer_idx),
                        kv_build_k_read_view(ctx, layer_idx, n_kv),
                        kv_build_v_read_view(ctx, layer_idx, n_kv),
                        kv_k_rot_at(layer_idx), kv_v_rot_at(layer_idx), use_flash_attn_, n_tokens, layer_idx, qsa_sel);
                }
                if (il == arch.n_layers - 1 && slice_before_last) {
                    cur = ggml_get_rows(ctx, cur, inp_out_id);
                    inpSA = ggml_get_rows(ctx, inpSA, inp_out_id);
                }
                ggml_tensor * ffn_res = ggml_add(ctx, cur, inpSA);
                ggml_tensor * pn = ops::build_norm(ctx, ffn_res, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
                ops::set_indexed_name(pn, "attn_post_norm", layer_idx);
                cur = (lw.ffn_gate_inp != nullptr)
                    ? ops::build_moe_ffn(ctx, gf, pn, lw, arch.moe, arch.ffn_act, layer_idx)
                    : ops::build_dense_ffn(ctx, pn, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, arch.ffn_act, layer_idx);
                ops::set_indexed_name(cur, "ffn_out", layer_idx);
                inpL = ggml_add(ctx, cur, ffn_res);
                ops::set_indexed_name(inpL, "l_out", layer_idx);
            }
            continue;
        }
        if (prune_shared && il == arch.n_layer_kv_from_start) {
            inpL = ggml_get_rows(ctx, inpL, inp_out_id);
            cur_pos = ggml_reshape_1d(
                ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, cur_pos, 1, n_tokens), inp_out_id), n_outputs);
            if (cur_mask) {
                ggml_tensor * m2 = ggml_get_rows(ctx, ggml_reshape_2d(ctx, cur_mask, n_kv, n_tokens), inp_out_id);
                if (m2->type != mask_type) { m2 = ggml_cast(ctx, m2, mask_type); }
                cur_mask = ggml_reshape_4d(ctx, m2, n_kv, n_outputs, 1, 1);
            }
            if (cur_mask_swa) {
                ggml_tensor * ms2 = ggml_get_rows(ctx, ggml_reshape_2d(ctx, cur_mask_swa, n_kv_swa, n_tokens), inp_out_id);
                if (ms2->type != mask_type) { ms2 = ggml_cast(ctx, ms2, mask_type); }
                cur_mask_swa = ggml_reshape_4d(ctx, ms2, n_kv_swa, n_outputs, 1, 1);
            }
            cur_n_rows = n_outputs;
        }
        const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                            arch.is_swa_layer[static_cast<size_t>(il)] != 0;
        ggml_tensor * layer_mask = is_swa ? cur_mask_swa : cur_mask;
        ggml_tensor * inpSA = inpL;
        ggml_tensor * eff_rope_factors = lw.rope_freqs;
        if (!eff_rope_factors && arch.rope_scaling.type == RopeScalingType::LongRope) {
            const bool use_long = (arch.rope_scaling.n_ctx_orig > 0 && cfg_.n_ctx > arch.rope_scaling.n_ctx_orig);
            eff_rope_factors = use_long ? lw.rope_long : lw.rope_short;
        }

        // 3a. Attention pre-norm (supports affine-free OLMo, Falcon dual norm, PostNorm-only).
        const bool is_parallel = arch.parallel_residual ||
                                 (arch.kind == ArchKind::StableLm && lw.ffn_norm == nullptr && !arch.norm_no_weight);
        const bool skip_attn_l = arch.allow_zero_attn_or_ffn && arch.head_at(il) == 0;
        const bool skip_ffn_l  = arch.allow_zero_attn_or_ffn && arch.ff_at(il) == 0 && !arch.moe.enabled;
        ggml_tensor * attn_norm_out = nullptr;
        if (!skip_attn_l && (lw.attn_norm != nullptr || arch.norm_no_weight)) {
            attn_norm_out = ops::build_norm(ctx, inpL, lw.attn_norm, lw.attn_norm_b, arch.norm_kind, arch.norm_eps);
            ops::set_indexed_name(attn_norm_out, "attn_norm", layer_idx);
        }
        ggml_tensor * cur = inpL;
        if (!skip_attn_l) {
            if (lw.attn_norm_2 != nullptr) {
                cur = ops::build_norm(ctx, inpL, lw.attn_norm_2, lw.attn_norm_2_b, arch.norm_kind, arch.norm_eps);
                ops::set_indexed_name(cur, "attn_norm_2", layer_idx);
            } else if (attn_norm_out != nullptr) {
                cur = attn_norm_out;
            }
            if (arch.is_mla_arch()) {
                cur = mla::build_mla_attention(
                    ctx, gf, cur, lw, arch, cur_pos, inp_kv_idxs, layer_mask,
                    kv_k_layer(layer_idx), kv_v_layer(layer_idx),
                    kv_build_k_read_view(ctx, layer_idx, n_kv),
                    kv_build_v_read_view(ctx, layer_idx, n_kv),
                    use_flash_attn_, cur_n_rows, layer_idx, eff_rope_factors, inp_attn_scale);
            } else {
                const bool has_kv_slot = (arch.kv_source_at(il) != -2);
                const bool layer_is_ring = is_swa && swa_ring && kv_.layer_is_swa_ring(layer_idx);
                const int32_t layer_n_kv = layer_is_ring ? n_kv_swa : n_kv;
                ggml_tensor * layer_kv_idxs = layer_is_ring ? inp_kv_idxs_swa : inp_kv_idxs;
                cur = ops::build_dense_layer_attn(
                    ctx, gf, cur, lw, arch, il, is_swa, cur_n_rows, layer_n_kv, cur_pos, layer_kv_idxs,
                    layer_mask,
                    has_kv_slot ? kv_k_layer(layer_idx) : nullptr,
                    has_kv_slot ? kv_v_layer(layer_idx) : nullptr,
                    has_kv_slot ? kv_build_k_read_view(ctx, layer_idx, layer_n_kv) : nullptr,
                    has_kv_slot ? kv_build_v_read_view(ctx, layer_idx, layer_n_kv) : nullptr,
                    has_kv_slot ? kv_k_rot_at(layer_idx) : nullptr,
                    has_kv_slot ? kv_v_rot_at(layer_idx) : nullptr,
                    eff_rope_factors, inp_attn_scale, use_flash_attn_);
            }
        }
        if (!prune_shared && il == arch.n_layers - 1 && slice_before_last) {
            cur   = ggml_get_rows(ctx, cur, inp_out_id);
            inpSA = ggml_get_rows(ctx, inpSA, inp_out_id);
            if (is_parallel && attn_norm_out) {
                attn_norm_out = ggml_get_rows(ctx, attn_norm_out, inp_out_id);
            }
        }
        if (skip_ffn_l) { continue; }

        // Optional post-attention norm (OLMo2, Gemma2, Gemma3, GLM4, Grok, MuseGlimmer; openai-moe/glm4moe apply after residual!)
        const float post_norm_eps = (arch.post_norm_eps > 0.0f) ? arch.post_norm_eps : arch.norm_eps;
        if (lw.attn_post_norm != nullptr && !arch.has_attn_post_norm_only && !arch.attn_post_norm_after_res) {
            cur = ops::build_norm(ctx, cur, lw.attn_post_norm, nullptr, arch.norm_kind, post_norm_eps);
            ops::set_indexed_name(cur, "attn_post_norm", layer_idx);
        }

        // 3h. Parallel residual (Phi2/GPT-NeoX-par/CommandR/Cohere2/Falcon/PLaMo/StableLM-par) OR sequential.
        if (is_parallel) {
            ggml_tensor * ffn_in = (arch.parallel_uses_attn_norm || lw.ffn_norm == nullptr)
                ? (attn_norm_out ? attn_norm_out : inpSA)
                : ops::build_norm(ctx, inpSA, lw.ffn_norm, lw.ffn_norm_b, arch.norm_kind, arch.norm_eps);
            ggml_tensor * ffn_out = lw.ffn_gate_inp != nullptr
                ? ops::build_moe_ffn(ctx, gf, ffn_in, lw, arch.moe, arch.ffn_act, layer_idx)
                : ops::build_dense_ffn(ctx, ffn_in, lw.ffn_gate, lw.ffn_gate_b,
                                       lw.ffn_up, lw.ffn_up_b, lw.ffn_down, lw.ffn_down_b,
                                       arch.ffn_act, layer_idx);
            ops::set_indexed_name(ffn_out, "ffn_out", layer_idx);
            ggml_tensor * combined = ggml_add(ctx, cur, ffn_out);
            if (arch.residual_scale != 1.0f) {
                combined = ggml_scale(ctx, combined, arch.residual_scale);
            }
            inpL = ggml_add(ctx, combined, inpSA);
        } else {
            if (arch.residual_scale != 1.0f) {
                cur = ggml_scale(ctx, cur, arch.residual_scale);
            }
            ggml_tensor * ffn_inp = skip_attn_l ? cur : ggml_add(ctx, cur, inpSA);
            ops::set_indexed_name(ffn_inp, "ffn_inp", layer_idx);

            // 3i. FFN pre-norm & 3j. Dense FFN, Gemma4 dual MoE, Arctic parallel MoE, Grok blended MoE, or standard MoE.
            if (arch.kind == ArchKind::Gemma4Moe && lw.ffn_gate_inp != nullptr) {
                ggml_tensor * mlp = ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps);
                ops::set_indexed_name(mlp, "ffn_norm_1", layer_idx);
                mlp = ops::build_dense_ffn(ctx, mlp, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, arch.ffn_act, layer_idx);
                mlp = ops::build_norm(ctx, mlp, lw.ffn_post_norm_1, nullptr, arch.norm_kind, arch.norm_eps);
                ops::set_indexed_name(mlp, "ffn_mlp", layer_idx);

                ggml_tensor * cur_moe = ops::build_norm(ctx, ffn_inp, lw.ffn_pre_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
                ops::set_indexed_name(cur_moe, "ffn_norm_2", layer_idx);
                ggml_tensor * r_in = ggml_rms_norm(ctx, ffn_inp, arch.norm_eps);
                r_in = ggml_scale(ctx, r_in, 1.0f / std::sqrt(static_cast<float>(arch.n_embd)));
                r_in = ggml_mul(ctx, r_in, lw.ffn_gate_inp_s);
                ggml_tensor * r_logits = ggml_mul_mat(ctx, lw.ffn_gate_inp, r_in);
                cur_moe = ops::build_moe_ffn(ctx, gf, cur_moe, lw, arch.moe, arch.ffn_act, layer_idx, r_logits);
                cur_moe = ops::build_norm(ctx, cur_moe, lw.ffn_post_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
                ops::set_indexed_name(cur_moe, "ffn_moe", layer_idx);

                cur = ggml_add(ctx, mlp, cur_moe);
                ops::set_indexed_name(cur, "ffn_moe_combined", layer_idx);
            } else {
                const bool post_res_attn_norm = (arch.has_attn_post_norm_only || arch.attn_post_norm_after_res) &&
                                                lw.attn_post_norm != nullptr;
                if (post_res_attn_norm) {
                    cur = ops::build_norm(ctx, ffn_inp, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
                    ops::set_indexed_name(cur, "attn_post_norm", layer_idx);
                } else if (lw.ffn_norm != nullptr || arch.norm_no_weight) {
                    cur = ops::build_norm(ctx, ffn_inp, lw.ffn_norm, lw.ffn_norm_b, arch.norm_kind, arch.norm_eps);
                    ops::set_indexed_name(cur, "ffn_norm", layer_idx);
                } else {
                    cur = ffn_inp;
                }

                if (arch.parallel_moe_from_inp && lw.ffn_gate_inp != nullptr) {
                    ggml_tensor * d_out = ops::build_dense_ffn(
                        ctx, cur, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b,
                        lw.ffn_down, lw.ffn_down_b, arch.ffn_act, layer_idx);
                    ggml_tensor * moe_in = ops::build_norm(ctx, inpSA, lw.ffn_norm_exps, nullptr, arch.norm_kind, arch.norm_eps);
                    ggml_tensor * m_out = ops::build_moe_ffn(
                        ctx, gf, moe_in, lw, arch.moe, arch.ffn_act, layer_idx,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, arch.router_logit_softcap);
                    cur = ggml_add(ctx, d_out, m_out);
                } else if (lw.ffn_gate_inp != nullptr) {
                    ggml_tensor * r_logits = (arch.moe.router_from_inp_l || lw.ffn_gate_chexps != nullptr)
                        ? ggml_mul_mat(ctx, lw.ffn_gate_inp, arch.moe.router_from_inp_l ? inpSA : cur)
                        : nullptr;
                    ggml_tensor * m_out = ops::build_moe_ffn(
                        ctx, gf, cur, lw, arch.moe, arch.ffn_act, layer_idx,
                        r_logits, nullptr, nullptr, nullptr, nullptr, nullptr, arch.router_logit_softcap);
                    if (lw.ffn_gate_chexps != nullptr && r_logits != nullptr) {
                        cur = ops::build_grovemoe_chexps(ctx, gf, m_out, r_logits, lw, arch.moe, layer_idx);
                    } else if (arch.grok_moe_dense_blend && lw.ffn_up != nullptr) {
                        ggml_tensor * d_out = ops::build_dense_ffn(
                            ctx, cur, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b,
                            lw.ffn_down, lw.ffn_down_b, arch.ffn_act, layer_idx);
                        cur = ggml_scale(ctx, ggml_add(ctx, d_out, m_out), 0.7071067811865476f);
                    } else {
                        cur = m_out;
                    }
                } else {
                    const float xp[4] = {
                        !arch.xielu_alpha_n.empty() ? arch.xielu_alpha_n[static_cast<size_t>(il)] : 0.0f,
                        !arch.xielu_alpha_p.empty() ? arch.xielu_alpha_p[static_cast<size_t>(il)] : 0.0f,
                        !arch.xielu_beta.empty()    ? arch.xielu_beta[static_cast<size_t>(il)]    : 0.0f,
                        !arch.xielu_eps.empty()     ? arch.xielu_eps[static_cast<size_t>(il)]     : 0.0f};
                    cur = ops::build_dense_ffn(ctx, cur,
                                               lw.ffn_gate, lw.ffn_gate_b,
                                               lw.ffn_up,   lw.ffn_up_b,
                                               lw.ffn_down, lw.ffn_down_b,
                                               arch.ffn_act, layer_idx,
                                               arch.xielu_alpha_n.empty() ? nullptr : xp);
                }
                ops::set_indexed_name(cur, "ffn_out", layer_idx);
            }

            // Optional post-FFN norm (OLMo2, Gemma2, Gemma3, GLM4, Grok, MuseGlimmer)
            if (lw.ffn_post_norm != nullptr) {
                cur = ops::build_norm(ctx, cur, lw.ffn_post_norm, nullptr, arch.norm_kind, post_norm_eps);
                ops::set_indexed_name(cur, "ffn_post_norm", layer_idx);
            }

            // 3k. FFN residual
            if (arch.residual_scale != 1.0f) {
                cur = ggml_scale(ctx, cur, arch.residual_scale);
            }
            inpL = ggml_add(ctx, cur, ffn_inp);
        }

        // 3l. Optional Gemma 4 per-layer embedding (PLE) residual
        if (inp_per_layer && lw.per_layer_inp_gate && lw.per_layer_proj && lw.per_layer_post_norm) {
            ggml_tensor * pe_in = inpL;
            ggml_tensor * pe = ggml_mul_mat(ctx, lw.per_layer_inp_gate, pe_in);
            pe = ggml_gelu(ctx, pe);
            ggml_tensor * inp_this = ggml_view_2d(
                ctx, inp_per_layer, inp_per_layer->ne[0], inp_per_layer->ne[1],
                inp_per_layer->nb[1], static_cast<size_t>(il) * inp_per_layer->nb[2]);
            if ((prune_shared && il >= arch.n_layer_kv_from_start) ||
                (!prune_shared && il == arch.n_layers - 1 && slice_before_last)) {
                inp_this = ggml_get_rows(ctx, inp_this, inp_out_id);
            }
            pe = ggml_mul(ctx, pe, inp_this);
            pe = ggml_mul_mat(ctx, lw.per_layer_proj, pe);
            pe = ops::build_norm(ctx, pe, lw.per_layer_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
            ops::set_indexed_name(pe, "per_layer_embd_out", layer_idx);
            inpL = ggml_add(ctx, pe_in, pe);
        }

        // 3m. Optional per-layer output scalar (Gemma 4)
        if (lw.layer_out_scale) {
            inpL = ggml_mul(ctx, inpL, lw.layer_out_scale);
            ops::set_indexed_name(inpL, "out_scaled", layer_idx);
        }
        ops::set_indexed_name(inpL, "l_out", layer_idx);
        if (arch.n_loops > 1 && arch.n_phys_layers > 0 && ((il + 1) % arch.n_phys_layers) == 0 &&
            (il + 1) < arch.n_layers && !arch.skip_loop_final_norm && model_->output_norm()) {
            inpL = ops::build_norm(ctx, inpL, model_->output_norm(), model_->output_norm_b(), arch.norm_kind, arch.norm_eps);
            ops::set_indexed_name(inpL, "loop_norm", layer_idx);
        }
    }

    // 4. Final norm + LM Head + optional final logit softcap + optional GPU greedy argmax + finite guard
    ggml_tensor * logits     = nullptr;
    ggml_tensor * argmax     = nullptr;
    ggml_tensor * logits_sum = nullptr;
    if (n_outputs > 0) {
        ggml_tensor * cur = nullptr;
        if (is_hybrid_ && arch.hc.enabled) {
            const bool full_rn = cap_want_resnorm && slice_last_layer && !slice_before_last && res_hc->ne[2] > n_outputs;
            ggml_tensor * hc_out = (!full_rn && slice_last_layer && !slice_before_last && res_hc->ne[2] > n_outputs)
                ? ggml_reshape_3d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, res_hc, arch.n_embd * arch.hc.count, res_hc->ne[2]), inp_out_id),
                                  arch.n_embd, arch.hc.count, n_outputs)
                : res_hc;
            cur = hybrid::build_hc_mix(
                ctx, hc_out, model_->hc_head_norm(), model_->hc_head_down(), model_->hc_head_up(),
                nullptr, nullptr, arch.n_embd, arch.hc.count, arch.norm_eps, -1).mixed;
        } else {
            const bool full_rn = cap_want_resnorm && !prune_shared && slice_last_layer && !slice_before_last && inpL->ne[1] > n_outputs;
            ggml_tensor * head_in = (!full_rn && !prune_shared && slice_last_layer && !slice_before_last && inpL->ne[1] > n_outputs)
                ? ggml_get_rows(ctx, inpL, inp_out_id)
                : inpL;
            if (model_->output_norm() != nullptr || arch.norm_no_weight) {
                cur = ops::build_norm(ctx, head_in, model_->output_norm(), model_->output_norm_b(), arch.norm_kind, arch.norm_eps);
            } else {
                cur = head_in;
            }
        }
        ggml_set_name(cur, "result_norm");

        ggml_tensor * lm_in = (cap_want_resnorm && slice_last_layer && cur->ne[1] > n_outputs)
            ? ggml_get_rows(ctx, cur, inp_out_id) : cur;
        logits = ggml_mul_mat(ctx, model_->output(), lm_in);
        if (model_->output_b()) {
            logits = ggml_add(ctx, logits, model_->output_b());
        }
// [Z10F-DENSE-BEGIN]
        if (arch.logit_scale != 1.0f) {
            logits = ggml_scale(ctx, logits, arch.logit_scale);
        }
// [Z10F-DENSE-END]
        if (arch.final_logit_softcap > 0.0f) {
            logits = ops::build_softcap(ctx, logits, arch.final_logit_softcap);
        }
        if (arch.n_vocab_out > 0 && arch.n_vocab_out < arch.n_vocab) {
            ggml_tensor * pad = ggml_fill(
                ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, arch.n_vocab - arch.n_vocab_out, logits->ne[1]), -3.402823466e+38F);
            logits = ggml_concat(ctx, logits, pad, 0);
        }
        ggml_set_name(logits, "result_output");
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        if (use_gpu_argmax && n_outputs == 1) {
            argmax = ggml_argmax(ctx, logits);
            ggml_set_name(argmax, "result_argmax");
            ggml_set_output(argmax);
            ggml_build_forward_expand(gf, argmax);

            logits_sum = ggml_sum_rows(ctx, logits);
            ggml_set_name(logits_sum, "result_logits_sum");
            ggml_set_output(logits_sum);
            ggml_build_forward_expand(gf, logits_sum);
        }
    } else if (cap_want_resnorm) {
        ggml_tensor * cur = (is_hybrid_ && arch.hc.enabled)
            ? hybrid::build_hc_mix(
                ctx, res_hc, model_->hc_head_norm(), model_->hc_head_down(), model_->hc_head_up(),
                nullptr, nullptr, arch.n_embd, arch.hc.count, arch.norm_eps, -1).mixed
            : ((model_->output_norm() != nullptr || arch.norm_no_weight)
                ? ops::build_norm(ctx, inpL, model_->output_norm(), model_->output_norm_b(), arch.norm_kind, arch.norm_eps)
                : inpL);
        ggml_set_name(cur, "result_norm");
        ggml_build_forward_expand(gf, cur);
    } else {
        ggml_build_forward_expand(gf, (is_hybrid_ && arch.hc.enabled && res_hc) ? res_hc : inpL);
    }

    // Opt-in Z6.1 A.1: mark ffn_moe_topk-* as graph outputs without eval_callback
    // so ggml-cuda kernel fusion stays enabled while capturing routing decisions post-sync.
    out_h.topk_nodes.clear();
    if (routing_trace_enabled_ && arch.moe.enabled) {
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int ni = 0; ni < n_nodes; ++ni) {
            ggml_tensor * node = ggml_graph_node(gf, ni);
            if (!node || node->type != GGML_TYPE_I32) { continue; }
            if (std::strncmp(node->name, "ffn_moe_topk-", 13) != 0) { continue; }
            const int32_t il = std::atoi(node->name + 13);
            if (il < 0 || il >= arch.n_layers) { continue; }
            ggml_set_output(node);
            out_h.topk_nodes.push_back({static_cast<uint16_t>(il), node});
        }
    }
// [Z10F-W4-NATIVE-EXT-BEGIN]
    tag_hidden_capture_nodes(ctx, gf, inp_layer0, inpL, res_hc, arch.n_embd, arch.hc.count, out_h);
// [Z10F-W4-NATIVE-EXT-END]

    out_h.gctx         = ctx;
    out_h.gf           = gf;
    out_h.inp_tokens   = inp_tokens;
    out_h.inp_embd     = inp_embd;
    out_h.inp_pos      = inp_pos;
    out_h.inp_kv_idxs  = inp_kv_idxs;
    out_h.inp_kv_idxs_swa = inp_kv_idxs_swa;
    out_h.inp_mask     = inp_mask;
    out_h.inp_mask_swa = inp_mask_swa;
    out_h.inp_out_id   = inp_out_id;
    out_h.inp_rs_read  = inp_rs_read;
    out_h.inp_rs_write = inp_rs_write;
    out_h.inp_ple_rows = inp_ple_rows;
    out_h.inp_ple_raw  = inp_ple_raw;
// [Z10F-DENSE-BEGIN]
    out_h.inp_attn_scale = inp_attn_scale;
// [Z10F-DENSE-END]
    out_h.qsa          = qsa_inp;
    out_h.logits       = logits;
    out_h.argmax       = argmax;
    out_h.logits_sum   = logits_sum;
    out_h.n_tokens     = n_tokens;
    out_h.n_seq_tokens = n_seq_tokens;
    out_h.n_seqs       = eff_n_seqs;
    out_h.n_kv         = n_kv;
    out_h.n_outputs    = n_outputs;
    out_h.host_embd    = use_host_embd;
    out_h.gpu_argmax   = (argmax != nullptr);
    out_h.valid        = true;
    return true;
}

} // namespace zwaan::native
