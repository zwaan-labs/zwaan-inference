// Zwaan QSA (Query-Sparse Attention) K-Pool & Lightning Indexer Ops (Z4.3).
// Zero llama.cpp dependencies (pure libggml compute ops).

#include "zwaan_qsa_ops.h"
#include "zwaan_arch_ops.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace zwaan::native::qsa {

namespace {

inline uint16_t f32_to_f16_qsa(float v) {
    if (v == 0.0f) { return 0x0000u; }
    if (std::isinf(v) && v < 0.0f) { return 0xFC00u; }
    return ggml_fp32_to_fp16(v);
}

inline int32_t ceil_pad_u32(int32_t x, int32_t align) {
    if (x <= 0) { return 1; }
    return ((x + align - 1) / align) * align;
}

} // namespace

bool build_kpool_plan(
        uint32_t                                                      kpool,
        uint32_t                                                      top_k,
        int32_t                                                       n_kv,
        int32_t                                                       n_kv_cap,
        const int32_t *                                               batch_seq_ids,
        const int32_t *                                               batch_positions,
        const int64_t *                                               batch_kv_idxs,
        int32_t                                                       n_tokens,
        const std::vector<std::vector<std::pair<int32_t, int32_t>>> & seq_cells,
        bool                                                          use_f16_mask,
        bool                                                          rebuild_all,
        QsaKpoolPlan &                                                out_plan) {
    out_plan = QsaKpoolPlan{};
    if (kpool < 2 || n_tokens <= 0 || n_kv <= 0 || n_kv_cap < n_kv) {
        return false;
    }

    // Determine unique sequences participating in this ubatch.
    std::vector<int32_t> uniq_seqs;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t s = batch_seq_ids ? batch_seq_ids[i] : 0;
        if (s < 0 || static_cast<size_t>(s) >= seq_cells.size()) { return false; }
        if (std::find(uniq_seqs.begin(), uniq_seqs.end(), s) == uniq_seqs.end()) {
            uniq_seqs.push_back(s);
        }
    }

    // Enumerate full pools of size `kpool` per sequence in cell rank order.
    struct PoolDesc {
        int32_t seq_id    = -1;
        size_t  rank0     = 0;
        int32_t first_pos = 0;
        int32_t last_pos  = 0;
        int32_t rep_cell  = 0;
        std::vector<int32_t> members;
    };
    std::vector<PoolDesc> pools;
    std::unordered_set<int32_t> touched_cells;
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (batch_kv_idxs && batch_kv_idxs[i] >= 0) {
            touched_cells.insert(static_cast<int32_t>(batch_kv_idxs[i]));
        }
    }

    for (int32_t s : uniq_seqs) {
        const auto & sc = seq_cells[static_cast<size_t>(s)];
        const size_t n_full = sc.size() / kpool;
        for (size_t p = 0; p < n_full; ++p) {
            PoolDesc pd{};
            pd.seq_id    = s;
            pd.rank0     = p * kpool;
            pd.first_pos = sc[pd.rank0].first;
            pd.last_pos  = sc[pd.rank0 + kpool - 1].first;
            pd.rep_cell  = sc[pd.rank0 + kpool - 1].second;
            pd.members.resize(kpool);
            for (uint32_t j = 0; j < kpool; ++j) {
                const int32_t cell = sc[pd.rank0 + j].second;
                if (cell < 0 || cell >= n_kv_cap) { return false; }
                pd.members[j] = cell;
            }
            pools.push_back(std::move(pd));
        }
    }

    const uint32_t n_pool_real = static_cast<uint32_t>(pools.size());
    const uint32_t n_pool = static_cast<uint32_t>(std::max<int32_t>(1, ceil_pad_u32(static_cast<int32_t>(n_pool_real), 1)));
    const uint32_t n_top_pool = std::min<uint32_t>(n_pool, top_k / kpool);

    // Select pools needing pooling/re-pooling this ubatch (unique rep_cell per scatter).
    std::vector<size_t> new_pool_indices;
    std::unordered_set<int32_t> seen_rep;
    for (size_t pi = 0; pi < pools.size(); ++pi) {
        const auto & pd = pools[pi];
        bool need = rebuild_all;
        if (!need) {
            for (int32_t c : pd.members) {
                if (touched_cells.count(c) > 0) { need = true; break; }
            }
        }
        if (need && seen_rep.insert(pd.rep_cell).second) {
            new_pool_indices.push_back(pi);
        }
    }
    const uint32_t n_new = std::max<uint32_t>(1u, static_cast<uint32_t>(new_pool_indices.size()));

    out_plan.kpool       = kpool;
    out_plan.n_pool      = n_pool;
    out_plan.n_pool_real = n_pool_real;
    out_plan.n_new       = n_new;
    out_plan.n_kv        = static_cast<uint32_t>(n_kv);
    out_plan.n_tokens    = static_cast<uint32_t>(n_tokens);
    out_plan.n_top_pool  = n_top_pool;
    out_plan.n_sel       = kpool * n_top_pool + (kpool - 1);

    // Fill pool_cells and pool_idxs (sentinel n_kv for padded pools).
    out_plan.pool_cells.assign(n_pool, 0);
    out_plan.pool_idxs.assign(static_cast<size_t>(kpool) * n_pool, n_kv);
    for (size_t pi = 0; pi < pools.size(); ++pi) {
        out_plan.pool_cells[pi] = pools[pi].rep_cell;
        for (uint32_t j = 0; j < kpool; ++j) {
            out_plan.pool_idxs[pi * kpool + j] = pools[pi].members[j];
        }
    }

    // Fill new_pool_idxs, new_pool_rep, new_pool_pos.
    // Note: when n_new == 1 and new_pool_indices is empty (decode step not completing a pool),
    // pick a safe dummy scatter slot at row 0 only if n_pool_real == 0, else re-pool pool 0 idempotently!
    out_plan.new_pool_idxs.assign(static_cast<size_t>(kpool) * n_new, 0);
    out_plan.new_pool_rep.assign(n_new, 0);
    out_plan.new_pool_pos.assign(static_cast<size_t>(4) * n_new, 0);
    if (!new_pool_indices.empty()) {
        for (size_t ni = 0; ni < new_pool_indices.size(); ++ni) {
            const auto & pd = pools[new_pool_indices[ni]];
            out_plan.new_pool_rep[ni] = static_cast<int64_t>(pd.rep_cell);
            for (uint32_t j = 0; j < kpool; ++j) {
                out_plan.new_pool_idxs[ni * kpool + j] = pd.members[j];
            }
            out_plan.new_pool_pos[static_cast<size_t>(0) * n_new + ni] = pd.first_pos;
            out_plan.new_pool_pos[static_cast<size_t>(1) * n_new + ni] = pd.first_pos;
            out_plan.new_pool_pos[static_cast<size_t>(2) * n_new + ni] = pd.first_pos;
            out_plan.new_pool_pos[static_cast<size_t>(3) * n_new + ni] = 0;
        }
    } else if (!pools.empty()) {
        // Idempotent re-pool of pool 0 so scatter never clobbers an unpooled raw key row.
        const auto & pd = pools[0];
        out_plan.new_pool_rep[0] = static_cast<int64_t>(pd.rep_cell);
        for (uint32_t j = 0; j < kpool; ++j) {
            out_plan.new_pool_idxs[j] = pd.members[j];
        }
        out_plan.new_pool_pos[0] = pd.first_pos;
        out_plan.new_pool_pos[1] = pd.first_pos;
        out_plan.new_pool_pos[2] = pd.first_pos;
        out_plan.new_pool_pos[3] = 0;
    }

    // Fill pool_mask [n_pool, n_tokens]: visible iff same sequence and pool.last_pos <= token.pos.
    const size_t mask_sz = static_cast<size_t>(n_pool) * static_cast<size_t>(n_tokens);
    if (use_f16_mask) {
        out_plan.pool_mask_f16.assign(mask_sz, f32_to_f16_qsa(-INFINITY));
    } else {
        out_plan.pool_mask_f32.assign(mask_sz, -INFINITY);
    }
    const uint16_t h0 = f32_to_f16_qsa(0.0f);

    // Fill tail_idxs [kpool - 1, n_tokens]: tokens inside the query's own incomplete block.
    const uint32_t tail_len = kpool - 1;
    out_plan.tail_idxs.assign(static_cast<size_t>(tail_len) * static_cast<size_t>(n_tokens), n_kv);

    for (int32_t ti = 0; ti < n_tokens; ++ti) {
        const int32_t s = batch_seq_ids ? batch_seq_ids[ti] : 0;
        const int32_t p = batch_positions[ti];
        const auto & sc = seq_cells[static_cast<size_t>(s)];

        // Mark visible complete pools (strictly <= p so a block completes only when last member is visible).
        for (size_t pi = 0; pi < pools.size(); ++pi) {
            if (pools[pi].seq_id == s && pools[pi].last_pos <= p) {
                if (use_f16_mask) {
                    out_plan.pool_mask_f16[static_cast<size_t>(ti) * n_pool + pi] = h0;
                } else {
                    out_plan.pool_mask_f32[static_cast<size_t>(ti) * n_pool + pi] = 0.0f;
                }
            }
        }

        // Find query's rank in sequence cell order (O(1) fast path for monotonic decode append).
        int64_t q_rank = -1;
        if (!sc.empty() && sc.back().first == p) {
            q_rank = static_cast<int64_t>(sc.size() - 1);
        } else {
            for (size_t r = 0; r < sc.size(); ++r) {
                if (sc[r].first == p) { q_rank = static_cast<int64_t>(r); break; }
            }
        }
        if (q_rank >= 0) {
            // Find the end of the last complete pool visible to `p`: (q_rank + 1) / kpool full blocks.
            const int64_t full_blocks = (q_rank + 1) / static_cast<int64_t>(kpool);
            const int64_t tail_start = full_blocks * static_cast<int64_t>(kpool);
            const int64_t n_tail = (q_rank + 1) - tail_start;
            for (int64_t j = 0; j < n_tail && j < static_cast<int64_t>(tail_len); ++j) {
                out_plan.tail_idxs[static_cast<size_t>(ti) * tail_len + static_cast<size_t>(j)] =
                    sc[static_cast<size_t>(tail_start + j)].second;
            }
        }
    }

    return true;
}

QsaGraphInputs create_qsa_graph_inputs(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        int32_t        kpool,
        int32_t        top_k,
        int32_t        n_pool,
        int32_t        n_new,
        int32_t        n_kv,
        int32_t        n_tokens,
        bool           use_f16_mask) {
    QsaGraphInputs inp{};
    inp.n_kv       = n_kv;
    inp.n_pool     = n_pool;
    inp.n_new      = n_new;
    inp.kpool      = kpool;
    inp.n_top_pool = std::min<int32_t>(n_pool, top_k / kpool);

    inp.pool_cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
    inp.pool_idxs  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
    inp.pool_mask  = ggml_new_tensor_2d(ctx, use_f16_mask ? GGML_TYPE_F16 : GGML_TYPE_F32, n_pool, n_tokens);
    inp.tail_idxs  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_name(inp.pool_cells, "qsa_pool_cells");
    ggml_set_name(inp.pool_idxs,  "qsa_pool_idxs");
    ggml_set_name(inp.pool_mask,  "qsa_pool_mask");
    ggml_set_name(inp.tail_idxs,  "qsa_tail_idxs");
    ggml_set_input(inp.pool_cells);
    ggml_set_input(inp.pool_idxs);
    ggml_set_input(inp.pool_mask);
    ggml_set_input(inp.tail_idxs);
    ggml_build_forward_expand(gf, inp.pool_cells);
    ggml_build_forward_expand(gf, inp.pool_idxs);
    ggml_build_forward_expand(gf, inp.pool_mask);
    ggml_build_forward_expand(gf, inp.tail_idxs);

    inp.new_pool_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_new);
    ggml_set_name(inp.new_pool_idxs, "qsa_new_pool_idxs");
    ggml_set_input(inp.new_pool_idxs);
    inp.new_pool_flat = ggml_reshape_1d(ctx, inp.new_pool_idxs, static_cast<int64_t>(kpool) * n_new);

    inp.new_pool_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_new);
    ggml_set_name(inp.new_pool_rep, "qsa_new_pool_rep");
    ggml_set_input(inp.new_pool_rep);

    inp.new_pool_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_new);
    ggml_set_name(inp.new_pool_pos, "qsa_new_pool_pos");
    ggml_set_input(inp.new_pool_pos);
    return inp;
}

ggml_tensor * build_qsa_sel_mask(
        ggml_context *         ctx,
        ggml_cgraph *          gf,
        ggml_tensor *          cur,
        ggml_tensor *          inp_pos,
        ggml_tensor *          inp_kv_idxs,
        ggml_tensor *          qsa_kpool_slab,
        const QsaGraphInputs & qsa_inp,
        const LayerWeights &   lw,
        const ModelArchDesc &  arch,
        bool                   use_flash_attn,
        bool                   use_lightning_indexer_op,
        bool                   use_fused_topk_mask_op,
        int32_t                n_tokens,
        int32_t                layer_idx) {
    const int64_t idx_dim    = arch.indexer.head_size;
    const int64_t n_idx_h    = arch.indexer.n_head;
    const int64_t kpool      = qsa_inp.kpool;
    const int64_t n_pool     = qsa_inp.n_pool;
    const int64_t n_new      = qsa_inp.n_new;
    const int64_t n_kv       = qsa_inp.n_kv;
    const int64_t n_top_pool = qsa_inp.n_top_pool;

    // 1. Write raw indexer keys [k_raw | 0] into per-layer qsa_kpool slab.
    ggml_tensor * k_raw = ggml_mul_mat(ctx, lw.indexer_k_proj, cur);
    ops::set_indexed_name(k_raw, "indexer_k_raw", layer_idx);
    ggml_tensor * pzero = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_concat(ctx, k_raw, pzero, 0); // [2*idx_dim, n_tokens]
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, qsa_kpool_slab, packed, inp_kv_idxs));

    // 2. Gather raw keys for new/dirty blocks, mean-pool, RMSNorm, IMRoPE at first member pos.
    ggml_tensor * raw_all = ggml_view_2d(ctx, qsa_kpool_slab, idx_dim, qsa_kpool_slab->ne[1],
                                         qsa_kpool_slab->nb[1], 0);
    ggml_tensor * rows = ggml_get_rows(ctx, raw_all, qsa_inp.new_pool_flat); // [idx_dim, kpool*n_new]
    rows = ggml_reshape_3d(ctx, rows, idx_dim, kpool, n_new);

    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx, rows, idx_dim, n_new, rows->nb[2],
                                           static_cast<size_t>(i) * rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx, pooled_new, slice) : ggml_cont(ctx, slice);
    }
    pooled_new = ggml_scale(ctx, pooled_new, 1.0f / static_cast<float>(kpool));
    pooled_new = ops::build_norm(ctx, pooled_new, lw.indexer_k_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);

    int32_t rsecs[4] = {
        static_cast<int32_t>(arch.hybrid.rope_sections[0]),
        static_cast<int32_t>(arch.hybrid.rope_sections[1]),
        static_cast<int32_t>(arch.hybrid.rope_sections[2]),
        static_cast<int32_t>(arch.hybrid.rope_sections[3]),
    };
    const int32_t * rsecs_ptr = (arch.rope_mode == RopeMode::Imrope) ? rsecs : nullptr;
    pooled_new = ggml_reshape_3d(ctx, pooled_new, idx_dim, 1, n_new);
    pooled_new = ops::build_rope(ctx, pooled_new, qsa_inp.new_pool_pos, lw.rope_freqs, arch.rope_mode,
                                 arch.rope_dim, arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale, rsecs_ptr);
    pooled_new = ggml_reshape_2d(ctx, pooled_new, idx_dim, n_new);
    ops::set_indexed_name(pooled_new, "indexer_pool_k_new", layer_idx);

    // 3. Scatter fresh pooled keys into upper half [idx_dim .. 2*idx_dim) at rep rows, then gather all n_pool.
    ggml_tensor * pooled_slab = ggml_view_2d(ctx, qsa_kpool_slab, idx_dim, qsa_kpool_slab->ne[1],
                                             qsa_kpool_slab->nb[1], static_cast<size_t>(idx_dim) * sizeof(float));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, pooled_slab, pooled_new, qsa_inp.new_pool_rep));
    ggml_tensor * pooled = ggml_get_rows(ctx, pooled_slab, qsa_inp.pool_cells); // [idx_dim, n_pool]

    // 4. Indexer queries [idx_dim, n_idx_h, n_tokens] with RMSNorm + IMRoPE.
    ggml_tensor * q = ggml_mul_mat(ctx, lw.indexer_q_proj, cur);
    q = ggml_reshape_3d(ctx, q, idx_dim, n_idx_h, n_tokens);
    q = ops::build_norm(ctx, q, lw.indexer_q_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
    q = ops::build_rope(ctx, q, inp_pos, lw.rope_freqs, arch.rope_mode,
                        arch.rope_dim, arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale, rsecs_ptr);
    ops::set_indexed_name(q, "indexer_q", layer_idx);

    // 5. Score pooled keys: sum_h relu(q_h . k_p) / sqrt(idx_dim) + pool_mask.
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_dim));
    ggml_tensor * score = nullptr;
    if (use_lightning_indexer_op && qsa_inp.pool_mask->type == GGML_TYPE_F16) {
        ggml_tensor * k_3d = ggml_reshape_3d(ctx, pooled, idx_dim, 1, n_pool);
        ggml_tensor * weights = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_idx_h, n_tokens), w_scale);
        score = ggml_lightning_indexer(ctx, q, k_3d, weights, qsa_inp.pool_mask);
    } else {
        // Portable exact plain-op equivalent (runs on CUDA for small n_idx_h=4 without CPU split!).
        ggml_tensor * q_2d = ggml_reshape_2d(ctx, q, idx_dim, n_idx_h * n_tokens);
        ggml_tensor * dots = ggml_mul_mat(ctx, pooled, q_2d); // [n_pool, n_idx_h * n_tokens]
        dots = ggml_relu(ctx, dots);
        dots = ggml_reshape_3d(ctx, dots, n_pool, n_idx_h, n_tokens);
        ggml_tensor * acc = ggml_cont(ctx, ggml_view_2d(ctx, dots, n_pool, n_tokens, dots->nb[2], 0));
        for (int64_t h = 1; h < n_idx_h; ++h) {
            ggml_tensor * sl = ggml_view_2d(ctx, dots, n_pool, n_tokens, dots->nb[2],
                                            static_cast<size_t>(h) * dots->nb[1]);
            acc = ggml_add(ctx, acc, sl);
        }
        acc = ggml_scale(ctx, acc, w_scale);
        ggml_tensor * pm_f32 = (qsa_inp.pool_mask->type == GGML_TYPE_F32)
            ? qsa_inp.pool_mask
            : ggml_cast(ctx, qsa_inp.pool_mask, GGML_TYPE_F32);
        score = ggml_add(ctx, acc, pm_f32);
    }
    ops::set_indexed_name(score, "indexer_score", layer_idx);

    // 6. Top-k pool selection + sparse mask construction.
    ggml_tensor * top_k = ggml_top_k(ctx, score, static_cast<int>(n_top_pool)); // [n_top_pool, n_tokens]
    ops::set_indexed_name(top_k, "indexer_top_k", layer_idx);

    const ggml_type type_mask = use_flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
    if (use_fused_topk_mask_op) {
        ggml_tensor * keep = ggml_fill(ctx, ggml_new_tensor_1d(ctx, type_mask, n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx, keep, top_k, score, qsa_inp.pool_idxs, qsa_inp.tail_idxs);
        ops::set_indexed_name(sel, "indexer_sel", layer_idx);
        return sel;
    }

    // Portable scatter fallback matching qwen4exp.cpp:978-1025 exactly.
    ggml_tensor * sel_idx = ggml_get_rows(ctx, qsa_inp.pool_idxs,
                                          ggml_reshape_1d(ctx, top_k, n_top_pool * n_tokens));
    sel_idx = ggml_reshape_2d(ctx, sel_idx, kpool * n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx, sel_idx, qsa_inp.tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    ggml_build_forward_expand(gf, sel_idx);

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx, zeros, 1, n_sel, n_tokens);

    ggml_tensor * top_score = ggml_get_rows(ctx, ggml_reshape_3d(ctx, score, 1, n_pool, n_tokens), top_k);
    ggml_tensor * live_pool = ggml_clamp(ctx, ggml_scale_bias(ctx, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx, ggml_repeat_4d(ctx, live_pool, kpool, n_top_pool, n_tokens, 1),
                                kpool * n_top_pool, n_tokens);
    ggml_tensor * live_tail = ggml_cast(ctx, qsa_inp.tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx, ggml_scale_bias(ctx, live_tail, -1.0f, static_cast<float>(n_kv)), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx, live_pool, live_tail, 0);

    ggml_tensor * dump  = ggml_scale_bias(ctx, ggml_cumsum(ctx, ggml_fill(ctx, live, 1.0f)), 1.0f, static_cast<float>(n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx, ggml_mul(ctx, ggml_sub(ctx, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx, mask_all, zeros, ggml_reshape_3d(ctx, sel_idx, n_sel, n_tokens, 1));
    sel = ggml_view_2d(ctx, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx, sel);
    ops::set_indexed_name(sel, "indexer_sel", layer_idx);
    return sel;
}

bool backend_supports_lightning_indexer(ggml_backend_t be, int64_t idx_dim, int64_t n_idx_heads) {
    if (!be) { return false; }
    std::vector<uint8_t> tmp(ggml_tensor_overhead() * 12 + 2048);
    ggml_init_params gp{tmp.size(), tmp.data(), true};
    ggml_context * pctx = ggml_init(gp);
    if (!pctx) { return false; }
    ggml_tensor * q = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, idx_dim, n_idx_heads, 1);
    ggml_tensor * k = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, idx_dim, 1, 16);
    ggml_tensor * w = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_idx_heads, 1);
    ggml_tensor * m = ggml_new_tensor_2d(pctx, GGML_TYPE_F16, 16, 1);
    ggml_tensor * op = ggml_lightning_indexer(pctx, q, k, w, m);
    const bool ok = ggml_backend_supports_op(be, op);
    ggml_free(pctx);
    return ok;
}

bool backend_supports_top_k_mask(
        ggml_backend_t be,
        ggml_type      mask_type,
        int64_t        n_kv,
        int64_t        kpool,
        int64_t        n_top_pool) {
    if (!be) { return false; }
    std::vector<uint8_t> tmp(ggml_tensor_overhead() * 12 + 2048);
    ggml_init_params gp{tmp.size(), tmp.data(), true};
    ggml_context * pctx = ggml_init(gp);
    if (!pctx) { return false; }
    ggml_tensor * keep = ggml_new_tensor_1d(pctx, mask_type, n_kv);
    ggml_tensor * topk = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_top_pool, 1);
    ggml_tensor * scr  = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_top_pool, 1);
    ggml_tensor * pi   = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, kpool, n_top_pool);
    ggml_tensor * ti   = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, kpool - 1, 1);
    ggml_tensor * op   = ggml_top_k_mask(pctx, keep, topk, scr, pi, ti);
    const bool ok = ggml_backend_supports_op(be, op);
    ggml_free(pctx);
    return ok;
}

} // namespace zwaan::native::qsa
