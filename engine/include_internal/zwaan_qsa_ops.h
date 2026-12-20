#pragma once
// Zwaan QSA (Query-Sparse Attention) K-Pool & Lightning Indexer Ops (Z4.3).
//
// Zero llama.cpp dependencies (pure libggml compute ops).
// Implements the exact Qwen4 QSA algorithm matching pinned llama.cpp (1579b02):
//   - Raw indexer keys & pooled representative keys packed in per-layer [2 * idx_dim, n_ctx] slabs
//   - Mean pooling over blocks of `kpool` ordered cells, followed by RMSNorm + IMRoPE at first member pos
//   - Portable head-summed ReLU dot-product scoring (uses ggml_lightning_indexer when supported, else exact plain ops)
//   - ggml_top_k selection + sparse mask construction (live pools + incomplete tail, -inf elsewhere)
//   - Fail-closed validation for unsupported kpool / top_k combinations

#include "zwaan_arch_desc.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <vector>

namespace zwaan::native::qsa {

// Tracks cell-order k-pool layout for each sequence (works identically for contiguous and paged KV).
struct QsaKpoolPlan {
    uint32_t             kpool        = 0;
    uint32_t             n_pool       = 0; // padded pool count fed to graph
    uint32_t             n_pool_real  = 0;
    uint32_t             n_new        = 0; // blocks to re-pool this ubatch (>= 1)
    uint32_t             n_kv         = 0;
    uint32_t             n_tokens     = 0;
    uint32_t             n_top_pool   = 0;
    uint32_t             n_sel        = 0; // kpool * n_top_pool + (kpool - 1)
    std::vector<int32_t> pool_cells;       // [n_pool] representative cell index (last member)
    std::vector<int32_t> pool_idxs;        // [kpool * n_pool] member cells (n_kv sentinel for pad)
    std::vector<uint16_t> pool_mask_f16;   // [n_pool * n_tokens] 0.0 / -inf
    std::vector<float>   pool_mask_f32;    // [n_pool * n_tokens] 0.0 / -inf (for plain-op fallback)
    std::vector<int32_t> tail_idxs;        // [(kpool - 1) * n_tokens] incomplete tail cells (n_kv sentinel)
    std::vector<int32_t> new_pool_idxs;    // [kpool * n_new] members to pool this ubatch
    std::vector<int64_t> new_pool_rep;     // [n_new] distinct scatter row indices
    std::vector<int32_t> new_pool_pos;     // [4 * n_new] IMRoPE positions [p, p, p, 0]
};

struct QsaGraphInputs {
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]
    ggml_tensor * pool_mask     = nullptr; // F16 or F32 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool * n_new]
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4 * n_new]
    int32_t       n_kv          = 0;
    int32_t       n_pool        = 0;
    int32_t       n_new         = 0;
    int32_t       kpool         = 0;
    int32_t       n_top_pool    = 0;
};

// Build exact k-pool input plan from current batch + KV cell mapping.
// `seq_cells[s]` is the ordered list of (pos, cell_idx) for sequence `s` INCLUDING the tokens in this ubatch.
// Note: pass `rebuild_all=true` after rollback/fork/attach/migration to deterministically recompute every pooled key.
bool build_kpool_plan(
    uint32_t                                               kpool,
    uint32_t                                               top_k,
    int32_t                                                n_kv,
    int32_t                                                n_kv_cap,
    const int32_t *                                        batch_seq_ids,
    const int32_t *                                        batch_positions,
    const int64_t *                                        batch_kv_idxs,
    int32_t                                                n_tokens,
    const std::vector<std::vector<std::pair<int32_t, int32_t>>> & seq_cells,
    bool                                                   use_f16_mask,
    bool                                                   rebuild_all,
    QsaKpoolPlan &                                         out_plan);

// Allocate QSA graph input tensors.
QsaGraphInputs create_qsa_graph_inputs(
    ggml_context * ctx,
    ggml_cgraph *  gf,
    int32_t        kpool,
    int32_t        top_k,
    int32_t        n_pool,
    int32_t        n_new,
    int32_t        n_kv,
    int32_t        n_tokens,
    bool           use_f16_mask);

// Build QSA sparse attention selection mask [n_kv, n_tokens] (0.0 for kept cells, -inf elsewhere).
// Matches qwen4exp.cpp:893-1028 mathematically across CPU and CUDA.
ggml_tensor * build_qsa_sel_mask(
    ggml_context *        ctx,
    ggml_cgraph *         gf,
    ggml_tensor *         cur,
    ggml_tensor *         inp_pos,
    ggml_tensor *         inp_kv_idxs,
    ggml_tensor *         qsa_kpool_slab, // [2 * idx_dim, n_ctx] F32
    const QsaGraphInputs & qsa_inp,
    const LayerWeights &  lw,
    const ModelArchDesc & arch,
    bool                  use_flash_attn,
    bool                  use_lightning_indexer_op,
    bool                  use_fused_topk_mask_op,
    int32_t               n_tokens,
    int32_t               layer_idx);

// Probe whether backend supports ggml_lightning_indexer for the model's exact head count/dim.
bool backend_supports_lightning_indexer(
    ggml_backend_t be,
    int64_t        idx_dim,
    int64_t        n_idx_heads);

// Probe whether backend supports fused ggml_top_k_mask.
bool backend_supports_top_k_mask(
    ggml_backend_t be,
    ggml_type      mask_type,
    int64_t        n_kv,
    int64_t        kpool,
    int64_t        n_top_pool);

} // namespace zwaan::native::qsa
