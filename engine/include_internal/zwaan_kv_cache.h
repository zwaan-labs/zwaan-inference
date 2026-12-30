#pragma once
// Zwaan Native Contiguous KV Cache (G3.3).
//
// Zero llama.cpp dependencies.
// Context-owned contiguous per-layer KV tensors ([n_embd_kv, kv_size_padded]) allocated
// transactionally through ZwaanBufferPool (ContextMutableGpu or ContextMutableHost).
// Uses non-transposed layout (v_trans = false) per G2.7 so quantized blocks (Q8_0/Q4_0)
// run along ne[0] (head_dim) and remain orthogonal to future paged token size (16/32/64).
//
// Rollback semantics:
// - Normal append-only execution uses O(1) watermark rollback (zero full-cache copies).
// - Overwrite ranges (pos_start < n_used) are tracked explicitly: if an overwrite fails
//   or cancels mid-execution, watermark rollback is unsafe and the caller must invalidate
//   the context rather than silently continuing with partially overwritten KV cells.

#include "zwaan_buffer_pool.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

struct KvCacheConfig {
    int64_t   n_layers    = 0;
    int64_t   n_head_kv   = 0;
    int64_t   head_dim_k  = 0;
    int64_t   head_dim_v  = 0;
    int32_t   n_ctx       = 0;
    int32_t   n_seq_max   = 1;
    ggml_type type_k      = GGML_TYPE_F16;
    ggml_type type_v      = GGML_TYPE_F16;
    bool      kv_offload         = true;  // true = GPU buffer when gpu_dev != nullptr; false = CPU host
    bool      flash_attn         = true;  // used to reject unsupported quant+attention combinations upfront
    bool      enable_kv_rotation = true;  // Walsh-Hadamard orthogonal rotation for quantized KV (P8)
    // Optional heterogeneous per-layer KV dimensions & layer-sharing map (e.g. Gemma 4).
    // Empty = uniform n_head_kv/head_dim_k/head_dim_v across all independent layers.
    std::vector<int64_t> n_head_kv_per_layer;
    std::vector<int64_t> head_dim_k_per_layer;
    std::vector<int64_t> head_dim_v_per_layer;
    std::vector<int32_t> kv_source_layer; // -1 = owns slab, >=0 = reuses earlier layer's slab
    std::vector<ggml_type> type_k_per_layer; // empty = uniform type_k (Z6.4 mixed KV dtype)
    std::vector<ggml_type> type_v_per_layer; // empty = uniform type_v
    // Optional SWA circular ring-buffer sizing (single-seq contiguous mode only).
    int64_t              sliding_window  = 0;
    int32_t              n_ubatch        = 0;
    std::vector<uint8_t> is_swa_layer;    // 1 = sliding-window layer, 0 = global attention
    bool                 enable_swa_ring = true;
};

// Lightweight non-owning view exposed to graph builders (future G4+ paged layouts can set page_size > 0).
struct KvCacheView {
    ggml_tensor * const * k_layers    = nullptr;
    ggml_tensor * const * v_layers    = nullptr;
    int64_t               n_layers    = 0;
    int64_t               n_head_kv   = 0;
    int64_t               head_dim_k  = 0;
    int64_t               head_dim_v  = 0;
    int32_t               n_ctx       = 0;
    int32_t               kv_size_pad = 0;
    int32_t               n_used      = 0;
    ggml_type             type_k      = GGML_TYPE_F16;
    ggml_type             type_v      = GGML_TYPE_F16;
    uint32_t              page_size   = 0; // 0 = contiguous (G3); {16, 32, 64} reserved for G4+
    bool                  on_gpu      = false;
};

enum class KvRollbackStatus : uint8_t {
    Ok                = 0,
    InvalidRange      = 1,
    NonContiguousHole = 2, // interior deletion unsupported in contiguous single-stream cache
};

struct KvWriteCheck {
    bool        ok           = false;
    bool        is_overwrite = false; // true if pos_start < n_used (partial abort requires invalidation)
    std::string error;
};

struct BatchKvPlan {
    bool                 ok             = false;
    bool                 is_overwrite   = false;
    bool                 overflow       = false;
    bool                 invalid_seq    = false;
    int32_t              active_kv_pad  = 256;
    std::vector<int64_t> kv_idxs;
    std::vector<int32_t> seq_ids;
    std::vector<int32_t> positions;
    std::vector<int32_t> saved_seq_n_used;
    std::vector<int32_t> allocated_cells;
    std::vector<std::pair<int32_t, int32_t>> saved_swa_slots; // (ring_slot, prev_pos)
    std::string          error;
};

class NativeKvCache {
public:
    NativeKvCache() = default;
    ~NativeKvCache();

    NativeKvCache(const NativeKvCache &) = delete;
    NativeKvCache & operator=(const NativeKvCache &) = delete;

    // Validate layout & allocate K/V buffers transactionally from `pool` (zero leak on failure).
    bool allocate(
        ZwaanBufferPool &     pool,
        ggml_backend_dev_t    gpu_device,
        const KvCacheConfig & cfg,
        std::string *         err_out = nullptr);

    void destroy();

    bool        is_allocated() const { return allocated_; }
    bool        on_gpu() const { return on_gpu_; }
    int32_t     n_ctx() const { return cfg_.n_ctx; }
    int32_t     n_seq_max() const { return cfg_.n_seq_max; }
    int32_t     kv_size_padded() const { return kv_size_pad_; }
    bool        is_swa_ring_active() const { return swa_ring_active_; }
    int32_t     swa_kv_capacity() const { return swa_ring_active_ ? swa_cap_ : kv_size_pad_; }
    bool        layer_is_swa_ring(int32_t il) const {
        return swa_ring_active_ && il >= 0 && il < static_cast<int32_t>(layer_swa_ring_.size()) &&
               layer_swa_ring_[static_cast<size_t>(il)] != 0;
    }
    int32_t     layer_kv_capacity(int32_t il) const {
        return layer_is_swa_ring(il) ? swa_cap_ : kv_size_pad_;
    }
    int32_t     layer_active_kv_padded(int32_t il, int32_t global_n_kv) const {
        return std::min<int32_t>(global_n_kv, layer_kv_capacity(il));
    }
    int32_t     swa_kv_slot(int32_t pos) const {
        return (swa_ring_active_ && swa_cap_ > 0 && pos >= 0) ? (pos % swa_cap_) : pos;
    }
    int32_t     swa_cell_pos(int32_t cell) const {
        return (cell >= 0 && cell < static_cast<int32_t>(swa_cell_pos_.size())) ? swa_cell_pos_[static_cast<size_t>(cell)] : -1;
    }
    int32_t     n_used() const { return total_cells_used_; }
    int32_t     pos_max() const { return seq_pos_max(0); }
    ggml_type   type_k() const { return cfg_.type_k; }
    ggml_type   type_v() const { return cfg_.type_v; }
    ggml_type   type_k_at(int32_t il) const {
        return (il >= 0 && il < static_cast<int32_t>(cfg_.type_k_per_layer.size()))
            ? cfg_.type_k_per_layer[static_cast<size_t>(il)] : cfg_.type_k;
    }
    ggml_type   type_v_at(int32_t il) const {
        return (il >= 0 && il < static_cast<int32_t>(cfg_.type_v_per_layer.size()))
            ? cfg_.type_v_per_layer[static_cast<size_t>(il)] : cfg_.type_v;
    }
    uint64_t    total_bytes() const { return total_bytes_; }

    // Sequence ownership & lifecycle (Z1.1)
    bool        create_seq(int32_t requested_seq_id, int32_t & out_seq_id, std::string * err_out = nullptr);
    bool        destroy_seq(int32_t seq_id, std::string * err_out = nullptr);
    bool        reset_seq(int32_t seq_id, std::string * err_out = nullptr);
    bool        is_seq_active(int32_t seq_id) const;
    int32_t     seq_n_used(int32_t seq_id) const;
    int32_t     seq_pos_max(int32_t seq_id) const;
    int32_t     cell_seq_id(int32_t cell) const {
        return (cell >= 0 && cell < static_cast<int32_t>(cell_seq_id_.size())) ? cell_seq_id_[static_cast<size_t>(cell)] : -1;
    }
    int32_t     cell_pos(int32_t cell) const {
        return (cell >= 0 && cell < static_cast<int32_t>(cell_pos_.size())) ? cell_pos_[static_cast<size_t>(cell)] : -1;
    }
    bool        is_contiguous_single_seq() const;

    // Transactional multi-sequence batch cell reservation & commit/abort.
    bool        prepare_batch_write(const int32_t * seq_ids, const int32_t * positions, size_t n_tokens, BatchKvPlan & plan);
    void        commit_batch_write(const BatchKvPlan & plan);
    void        abort_batch_write(const BatchKvPlan & plan);

    // Padded active KV length for graph construction (multiple of 256, <= kv_size_padded).
    int32_t     active_kv_padded(int32_t pos_end_exclusive) const;

    KvCacheView view() const;

    // Validate write window [pos_start, pos_start + n_tokens) before running compute graph.
    KvWriteCheck check_write_range(int32_t pos_start, int32_t n_tokens) const;

    // Advance committed high-water mark after graph compute succeeds.
    void commit_write(int32_t pos_start, int32_t n_tokens);

    // O(1) logical reset (no reallocation).
    void clear();

    // O(1) watermark rollback to [0, new_n_used).
    bool truncate(int32_t new_n_used);

    // Range rollback [pos_min, pos_max) (-1 = unbounded tail) on seq_id (-1 = all active sequences).
    KvRollbackStatus rollback_range(int32_t pos_min, int32_t pos_max);
    KvRollbackStatus rollback_seq_range(int32_t seq_id, int32_t pos_min, int32_t pos_max);

    // Direct per-layer cache tensor accessors (used with ggml_set_rows for invariant decode graphs).
    ggml_tensor * k_layer(int32_t il) const { return k_layers_[static_cast<size_t>(il)]; }
    ggml_tensor * v_layer(int32_t il) const { return v_layers_[static_cast<size_t>(il)]; }
    uint64_t      graph_layout_fingerprint() const;
    int64_t n_head_kv_at(int32_t il) const {
        return (il >= 0 && il < static_cast<int32_t>(cfg_.n_head_kv_per_layer.size()))
            ? cfg_.n_head_kv_per_layer[static_cast<size_t>(il)] : cfg_.n_head_kv;
    }
    int64_t head_dim_k_at(int32_t il) const {
        return (il >= 0 && il < static_cast<int32_t>(cfg_.head_dim_k_per_layer.size()))
            ? cfg_.head_dim_k_per_layer[static_cast<size_t>(il)] : cfg_.head_dim_k;
    }
    int64_t head_dim_v_at(int32_t il) const {
        return (il >= 0 && il < static_cast<int32_t>(cfg_.head_dim_v_per_layer.size()))
            ? cfg_.head_dim_v_per_layer[static_cast<size_t>(il)] : cfg_.head_dim_v;
    }
    int32_t kv_source_at(int32_t il) const {
        return (il >= 0 && il < static_cast<int32_t>(cfg_.kv_source_layer.size()))
            ? cfg_.kv_source_layer[static_cast<size_t>(il)] : -1;
    }

    // Shared orthogonal Walsh-Hadamard rotation matrices (non-null only when quantized KV rotation is active).
    ggml_tensor * k_rot() const { return k_rot_; }
    ggml_tensor * v_rot() const { return v_rot_; }
    ggml_tensor * k_rot_at(int32_t il) const { return ggml_is_quantized(type_k_at(il)) ? k_rot_ : nullptr; }
    ggml_tensor * v_rot_at(int32_t il) const { return ggml_is_quantized(type_v_at(il)) ? v_rot_ : nullptr; }
    int32_t       n_rot_k() const { return n_rot_k_; }
    int32_t       n_rot_v() const { return n_rot_v_; }

    // Build graph views for layer `il` (zero heap allocation).
    ggml_tensor * build_k_write_view(ggml_context * ctx, int32_t il, int32_t pos_start, int32_t n_tokens) const;
    ggml_tensor * build_v_write_view(ggml_context * ctx, int32_t il, int32_t pos_start, int32_t n_tokens) const;
    ggml_tensor * build_k_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const;
    ggml_tensor * build_v_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const;

    // Read out raw K and V bytes for layer `il` (positions [0, n_rows)) into host buffer (for differential checks).
    bool copy_layer_k_to_host(int32_t il, int32_t n_rows, std::vector<uint8_t> & out) const;
    bool copy_layer_v_to_host(int32_t il, int32_t n_rows, std::vector<uint8_t> & out) const;

private:
    ZwaanBufferPool *          pool_        = nullptr;
    ggml_context *             ggml_ctx_    = nullptr;
    KvCacheConfig              cfg_{};
    int32_t                         kv_size_pad_      = 0;
    int32_t                         n_used_           = 0;
    int32_t                         total_cells_used_ = 0;
    int32_t                         free_cursor_      = 0;
    uint64_t                        total_bytes_      = 0;
    bool                            on_gpu_           = false;
    bool                            allocated_        = false;
    uint64_t                        allocation_generation_ = 0;
    std::vector<int32_t>            cell_seq_id_;
    std::vector<int32_t>            cell_pos_;
    bool                            swa_ring_active_  = false;
    int32_t                         swa_cap_          = 0;
    std::vector<uint8_t>            layer_swa_ring_;
    std::vector<int32_t>            swa_cell_pos_;
    std::vector<bool>               seq_active_;
    std::vector<int32_t>            seq_n_used_;
    std::vector<std::vector<int32_t>> seq_cells_;
    std::vector<BufferHandle>       pool_handles_;
    std::vector<ggml_tensor *> k_layers_;
    std::vector<ggml_tensor *> v_layers_;
    ggml_tensor *              k_rot_   = nullptr;
    ggml_tensor *              v_rot_   = nullptr;
    int32_t                    n_rot_k_ = 0;
    int32_t                    n_rot_v_ = 0;
};

// Helper: validate whether a KV dtype combination is supported for the given head_dim and attention mode.
bool validate_kv_config(const KvCacheConfig & cfg, std::string * err_out);

} // namespace zwaan::native
