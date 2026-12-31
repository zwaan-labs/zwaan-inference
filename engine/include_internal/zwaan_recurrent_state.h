#pragma once
// Zwaan Native Hybrid Recurrent, Convolution, PLE-Conv & QSA K-Pool State Store (Z4.2 / #27).
//
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).
// Owns per-sequence O(1) mutable recurrent/conv state across hybrid architectures
// (Gated DeltaNet for qwen35/qwen35moe/qwen3next/qwen4exp, plus Qwen4 PLE dilated
// depthwise conv history and optional QSA sparse-indexer K-pool cache slabs).
//
// Invariants:
// - Strict sequence isolation: each active seq_id owns a disjoint slot; destroy/reset
//   zero-fills every layer slice for that slot immediately.
// - Atomic transactions: prepare_batch_write() captures pre-step state bytes for affected
//   sequences; abort_batch_write() restores exact pre-step bytes so KV + recurrent state
//   always roll back together (or caller invalidates context fail-closed).
// - Compatibility-checked snapshots: prefix checkpoints store exact StateCompatDescriptor,
//   isolation_domain, token_ids, and FNV-1a checksum; partial or incompatible restore is rejected.
// - Checksum-verified lossless GPU<->Host physical relocation preserves state validity.

#include "zwaan_buffer_pool.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_paged_kv.h"
#include "zwaan_state_compat.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native {

enum class RecurrentStatus : int32_t {
    Ok                   = 0,
    InvalidArgument      = 1,
    InactiveSequence     = 2,
    OutOfMemory          = 3,
    Unsupported          = 4,
    IncompatibleState    = 5,
    IntegrityMismatch    = 6,
    NoCheckpoint         = 7,
    TransferFailed       = 8,
    IntegerOverflow      = 9,
    InternalError        = 10,
};

const char * recurrent_status_name(RecurrentStatus st);

struct RecurrentLayerSpec {
    int32_t layer_idx      = -1;
    bool    is_recurrent   = false;
    bool    is_ple_conv    = false;
    bool    is_qsa_kpool   = false;
    int64_t conv_cols      = 0; // ssm_d_conv - 1
    int64_t conv_channels  = 0; // 2*key_dim + value_dim
    int64_t ssm_elems      = 0; // head_v_dim * head_v_dim * num_v_heads
    int64_t ple_hist_cols  = 0; // (ple_conv_kernel - 1) * ple_ngram_size
    int64_t ple_channels   = 0; // hc_count * n_embd
    int64_t qsa_kpool_dim  = 0; // 2 * indexer_head_size (raw | pooled)
};

struct RecurrentStoreConfig {
    RecurrentStateSchema            schema;
    std::vector<RecurrentLayerSpec> layers;
    int32_t                         n_seq_max            = 1;
    int32_t                         n_ctx                = 0;   // used only when any layer has is_qsa_kpool
    bool                            offload_to_gpu       = true;
    bool                            use_pinned_host      = true;
    bool                            enable_tx_backups    = true;
    uint64_t                        max_checkpoint_bytes = 256ULL << 20;
    uint32_t                        max_checkpoints      = 16;
    StateCompatDescriptor           compat;
};

struct RecurrentStateSnapshot {
    int32_t               prefix_len        = 0;
    uint32_t              seq_gen           = 0;
    int32_t               owner_seq_id      = -1;
    const void *          origin_store      = nullptr;
    std::string           isolation_domain;
    std::vector<int32_t>  token_ids;
    StateCompatDescriptor compat;
    uint64_t              checksum          = 0;
    std::vector<uint8_t>  conv_bytes;
    std::vector<uint8_t>  ssm_bytes;
    std::vector<uint8_t>  ple_bytes;
    bool                  valid             = false;
};

struct RecurrentTxHandle {
    bool                 valid            = false;
    bool                 on_gpu_shadow    = false;
    bool                 has_host_payload = false;
    int32_t              seq_id           = -1;
    uint32_t             seq_gen          = 0;
    uint64_t             tier_epoch       = 0;
    int32_t              prefix_len       = 0;
    size_t               token_ids_len    = 0;
    const void *         origin_store     = nullptr;
    std::string          isolation_domain;
    // Reusable host/VRAM-tight fallback scratch buffers (retained across steps; zero per-step realloc).
    std::vector<uint8_t> conv_scratch;
    std::vector<uint8_t> ssm_scratch;
    std::vector<uint8_t> ple_scratch;
};

struct RecurrentBatchBackup {
    int32_t              seq_id         = -1;
    int32_t              prev_n_used    = 0;
    size_t               prev_tok_len   = 0;
    bool                 on_gpu_shadow  = false;
    bool                 outer_tx_owned = false;
    std::vector<uint8_t> conv_bytes;
    std::vector<uint8_t> ssm_bytes;
    std::vector<uint8_t> ple_bytes;
    uint64_t             checksum       = 0;
};

struct RecurrentBatchPlan {
    bool                              ok             = false;
    bool                              has_backups    = false;
    bool                              is_overwrite   = false;
    bool                              committed      = false;
    bool                              aborted        = false;
    uint64_t                          tier_epoch     = 0;
    std::vector<int32_t>              touched_seqs;
    std::vector<uint32_t>             touched_gens;
    std::vector<std::vector<int32_t>> appended_tokens;
    std::vector<RecurrentBatchBackup> backups;
    std::string                       error;
};

struct RecurrentStats {
    KvTier   active_tier        = KvTier::Host;
    uint64_t gpu_bytes_total    = 0;
    uint64_t host_bytes_total   = 0;
    uint64_t state_bytes_seq    = 0;
    uint64_t conv_bytes_seq     = 0;
    uint64_t ssm_bytes_seq      = 0;
    uint64_t ple_bytes_seq      = 0;
    uint64_t qsa_kpool_bytes    = 0;
    uint64_t checkpoint_count   = 0;
    uint64_t checkpoint_bytes   = 0;
    uint64_t checkpoint_hits    = 0;
    uint64_t checkpoint_misses  = 0;
    uint64_t tx_backups         = 0;
    uint64_t tx_rollbacks       = 0;
    uint64_t fork_copies        = 0;
    uint64_t mig_h2d_count      = 0;
    uint64_t mig_d2h_count      = 0;
    uint64_t mig_bytes          = 0;
    uint64_t mig_failures       = 0;
};

class RecurrentStateStore {
public:
    RecurrentStateStore() = default;
    ~RecurrentStateStore();

    RecurrentStateStore(const RecurrentStateStore &) = delete;
    RecurrentStateStore & operator=(const RecurrentStateStore &) = delete;

    RecurrentStatus allocate(
        ZwaanBufferPool &            pool,
        ggml_backend_dev_t           gpu_device,
        ggml_backend_t               gpu_backend,
        ggml_backend_t               cpu_backend,
        const RecurrentStoreConfig & cfg,
        std::string *                err_out = nullptr);

    void destroy();

    bool is_allocated() const { return allocated_; }
    bool has_gpu() const { return has_gpu_; }
    bool d2d_backup_active() const { return d2d_backup_active_; }
    KvTier active_tier() const { return active_tier_; }
    int32_t n_seq_max() const { return cfg_.n_seq_max; }
    const RecurrentStoreConfig & config() const { return cfg_; }
    const StateCompatDescriptor & compat_descriptor() const { return cfg_.compat; }
    void set_compat_descriptor(const StateCompatDescriptor & desc);

    // Direct per-layer GGML state tensors (nullptr for layers without that state type).
    ggml_tensor * conv_layer(int32_t il) const;
    ggml_tensor * ssm_layer(int32_t il) const;
    ggml_tensor * ple_conv_layer(int32_t il) const;
    ggml_tensor * qsa_kpool_layer(int32_t il) const;

    // Sequence lifecycle & strict isolation.
    RecurrentStatus create_seq(int32_t requested_seq_id, int32_t & out_seq_id, std::string * err_out = nullptr);
    RecurrentStatus destroy_seq(int32_t seq_id, std::string * err_out = nullptr);
    RecurrentStatus reset_seq(int32_t seq_id, std::string * err_out = nullptr);
    RecurrentStatus clear_all(std::string * err_out = nullptr);
    RecurrentStatus set_seq_isolation_domain(int32_t seq_id, const std::string & domain, std::string * err_out = nullptr);
    std::string     seq_isolation_domain(int32_t seq_id) const;
    bool            is_seq_active(int32_t seq_id) const;
    int32_t         seq_n_used(int32_t seq_id) const;
    const std::vector<int32_t> & seq_tokens_ref(int32_t seq_id) const;
    std::vector<int32_t> seq_tokens(int32_t seq_id) const;

    // Atomic batch transaction (captures pre-step recurrent/conv/PLE state for rollback).
    RecurrentStatus prepare_batch_write(
        const int32_t *      tokens,
        const int32_t *      seq_ids,
        const int32_t *      positions,
        size_t               n_tokens,
        RecurrentBatchPlan & plan,
        bool                 skip_tx_backups = false);
    void            commit_batch_write(RecurrentBatchPlan & plan);
    RecurrentStatus abort_batch_write(RecurrentBatchPlan & plan, std::string * err_out = nullptr);

    // Lightweight reusable speculative transaction (async GPU D2D shadow or reusable host scratch; zero FNV-1a).
    RecurrentStatus begin_seq_tx(int32_t seq_id, RecurrentTxHandle & tx, std::string * err_out = nullptr);
    void            commit_seq_tx(RecurrentTxHandle & tx);
    RecurrentStatus rollback_seq_tx(RecurrentTxHandle & tx, std::string * err_out = nullptr);

    // Explicit snapshots & compatibility-checked prefix reuse.
    RecurrentStatus save_seq_snapshot(int32_t seq_id, RecurrentStateSnapshot & out_snap, std::string * err_out = nullptr) const;
    RecurrentStatus restore_seq_snapshot(
        int32_t                        seq_id,
        const RecurrentStateSnapshot & snap,
        const StateCompatDescriptor &  current_compat,
        StateTransitionKind            transition,
        bool                           physical_move_checksum_verified,
        std::string *                  err_out = nullptr,
        bool                           allow_unverified_same_seq_live = false);

    RecurrentStatus seal_prefix_checkpoint(int32_t seq_id, int32_t prefix_len, std::string * err_out = nullptr);
    RecurrentStatus find_and_restore_prefix_checkpoint(
        int32_t                       seq_id,
        const std::vector<int32_t> &  tokens,
        const StateCompatDescriptor & current_compat,
        int32_t &                     out_reused_tokens,
        std::string *                 err_out = nullptr);
    RecurrentStatus rollback_seq_to_checkpoint(
        int32_t                       seq_id,
        int32_t                       target_len,
        const StateCompatDescriptor & current_compat,
        std::string *                 err_out = nullptr);
    void clear_checkpoints();

    // Atomic fork (copies full recurrent/conv/PLE state + checks isolation domain & prefix length).
    RecurrentStatus fork_seq_state(
        int32_t       src_seq_id,
        int32_t       dst_seq_id,
        int32_t       expected_prefix_len,
        std::string * err_out = nullptr);

    // Keep physical QSA k-pool slabs synchronized when PagedKvCache COW-copies, compacts, or migrates blocks.
    struct QsaSlotRemap {
        uint32_t src_slot = 0;
        uint32_t dst_slot = 0;
        uint32_t n_rows   = 0;
    };
    bool            has_qsa_kpool_capacity(uint64_t required_rows) const;
    RecurrentStatus copy_qsa_kpool_rows(
        uint32_t      src_row_start,
        uint32_t      dst_row_start,
        uint32_t      n_rows,
        std::string * err_out = nullptr);
    RecurrentStatus copy_qsa_kpool_slots(
        KvTier        expected_tier,
        uint32_t      src_slot,
        uint32_t      dst_slot,
        uint32_t      block_size,
        uint32_t      n_rows,
        std::string * err_out = nullptr);
    RecurrentStatus remap_qsa_kpool_slots(
        const std::vector<QsaSlotRemap> & remaps,
        uint32_t                          block_size,
        std::string *                     err_out = nullptr);

    // Checksum verification & lossless GPU<->Host state relocation.
    RecurrentStatus compute_seq_checksum(int32_t seq_id, uint64_t & out_checksum, std::string * err_out = nullptr) const;
    RecurrentStatus verify_seq_integrity(int32_t seq_id, uint64_t expected_checksum, std::string * err_out = nullptr) const;
    RecurrentStatus migrate_all_tier(
        KvTier                            dst_tier,
        bool                              verify_checksum,
        std::string *                     err_out = nullptr,
        const std::vector<QsaSlotRemap> * qsa_remap = nullptr,
        uint32_t                          qsa_block_size = 0);

#ifdef ZWAAN_ENABLE_TEST_HOOKS
    // Test-only negative-control hook to flip a byte in live state (never compiled into production or C ABI).
    bool corrupt_seq_byte_for_test(int32_t seq_id, size_t offset);
#endif

    RecurrentStats stats() const;

private:
    struct SeqMeta {
        bool                 active = false;
        uint32_t             gen    = 1;
        int32_t              n_used = 0;
        std::string          isolation_domain;
        std::vector<int32_t> token_ids;
    };

    struct LayerBufs {
        ggml_tensor * conv      = nullptr;
        ggml_tensor * ssm       = nullptr;
        ggml_tensor * ple_conv  = nullptr;
        ggml_tensor * qsa_kpool = nullptr;
        ggml_tensor * conv_bak  = nullptr;
        ggml_tensor * ssm_bak   = nullptr;
        ggml_tensor * ple_bak   = nullptr;
        size_t        conv_row_bytes = 0;
        size_t        ssm_row_bytes  = 0;
        size_t        ple_row_bytes  = 0;
    };

    bool d2d_backup_env_enabled_locked() const {
        return policy_snap_.get().recr_d2d_backup_disable == 0u;
    }
    void sync_gpu_locked() const;
    bool copy_seq_shadow_locked(int32_t seq_id, bool save_to_shadow, std::string * err_out, bool sync_ops = true);
    RecurrentStatus copy_qsa_kpool_rows_locked(
        uint32_t      src_row_start,
        uint32_t      dst_row_start,
        uint32_t      n_rows,
        std::string * err_out);
    RecurrentStatus validate_qsa_remaps_locked(
        const std::vector<QsaSlotRemap> & remaps,
        uint32_t                          block_size,
        std::string *                     err_out) const;

    std::string default_domain_locked(int32_t seq_id, uint32_t gen) const;
    bool zero_seq_slot_locked(int32_t seq_id, std::string * err_out);
    bool read_seq_bytes_locked(int32_t seq_id, std::vector<uint8_t> & conv_out,
                               std::vector<uint8_t> & ssm_out, std::vector<uint8_t> & ple_out,
                               std::string * err_out) const;
    bool write_seq_bytes_locked(int32_t seq_id, const std::vector<uint8_t> & conv_in,
                                const std::vector<uint8_t> & ssm_in, const std::vector<uint8_t> & ple_in,
                                std::string * err_out);
    uint64_t hash_seq_payload_locked(const std::vector<uint8_t> & conv_b,
                                     const std::vector<uint8_t> & ssm_b,
                                     const std::vector<uint8_t> & ple_b) const;
    bool allocate_tier_buffers_locked(KvTier tier, std::vector<LayerBufs> & out_layers,
                                      std::vector<BufferHandle> & out_handles,
                                      ggml_context *& out_ctx, uint64_t & out_bytes,
                                      std::string * err_out,
                                      bool * out_has_shadow = nullptr,
                                      bool allow_gpu_shadow = true);
    void evict_checkpoints_locked();
    void destroy_locked();

    mutable std::mutex           mu_;
    ZwaanBufferPool *            pool_        = nullptr;
    ggml_backend_dev_t           gpu_dev_     = nullptr;
    ggml_backend_t               gpu_backend_ = nullptr;
    ggml_backend_t               cpu_backend_ = nullptr;
    ggml_context *               ggml_ctx_    = nullptr;
    RecurrentStoreConfig         cfg_{};
    bool                         allocated_   = false;
    bool                         has_gpu_     = false;
    bool                         d2d_backup_active_ = false;
    KvTier                       active_tier_ = KvTier::Host;
    uint64_t                     tier_bytes_  = 0;
    uint64_t                     tier_epoch_  = 0;
    uint64_t                     qsa_bytes_   = 0;
    size_t                       conv_seq_bytes_ = 0;
    size_t                       ssm_seq_bytes_  = 0;
    size_t                       ple_seq_bytes_  = 0;
    std::vector<BufferHandle>    handles_;
    std::vector<LayerBufs>       layers_;
    std::vector<SeqMeta>         seqs_;
    std::vector<uint8_t>         tx_owns_gpu_shadow_;
    std::vector<uint32_t>        tx_active_gen_;
    std::vector<uint64_t>        tx_active_epoch_;
    std::vector<uint8_t>         shadow_meta_scratch_;
    std::list<RecurrentStateSnapshot> checkpoints_; // LRU: front = newest
    uint64_t                     checkpoint_bytes_ = 0;
    mutable ZwaanPolicySnapshot  policy_snap_{};
    RecurrentStats               counters_{};
};

inline void bind_qsa_paged_aux_mirror(PagedKvCache & pkv, RecurrentStateStore & recr, bool & qsa_dirty_flag) {
    PagedAuxMirrorCallbacks cb{};
    cb.user_data      = &recr;
    cb.dirty_flag_out = &qsa_dirty_flag;
    cb.copy_slots = [](void * ud, KvTier tier, uint32_t src_slot, uint32_t dst_slot,
                       uint32_t block_size, uint32_t n_rows, std::string * err_out) -> bool {
        return static_cast<RecurrentStateStore *>(ud)->copy_qsa_kpool_slots(
                   tier, src_slot, dst_slot, block_size, n_rows, err_out) == RecurrentStatus::Ok;
    };
    cb.has_tier_coupled_aux = [](void * ud) -> bool {
        return static_cast<const RecurrentStateStore *>(ud)->stats().qsa_kpool_bytes > 0u;
    };
    pkv.set_aux_mirror(cb);
}

} // namespace zwaan::native
