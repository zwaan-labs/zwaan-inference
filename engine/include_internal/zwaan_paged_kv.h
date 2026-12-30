#pragma once
// Zwaan Native Heterogeneous Paged KV Cache (Z2.0 - Z2.3).
//
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).
// Separates logical ownership (sequence block tables, BlockHandle with generation,
// ref_count, exec_pins, exact PrefixIdentity) from physical placement
// (KvTier::Gpu and KvTier::Host slabs of identical K/V dtype).
//
// Contiguous NativeKvCache remains intact as the default comparison oracle.

#include "zwaan_buffer_pool.h"
#include "zwaan_glm_elastic.h"
#include "zwaan_kv_cache.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native {

struct StateCompatDescriptor;

enum class KvTier : uint8_t {
    Host = 0,
    Gpu  = 1,
};

enum class BlockState : uint8_t {
    Free            = 0,
    PrivateWritable = 1,
    SharedImmutable = 2,
    Migrating       = 3,
};

enum class PagedKvStatus : int32_t {
    Ok                 = 0,
    InvalidArgument    = 1,
    InvalidHandle      = 2,
    StaleHandle        = 3,
    InactiveSequence   = 4,
    OutOfMemory        = 5,
    ContextOverflow    = 6,
    RefCountOverflow   = 7,
    RefCountUnderflow  = 8,
    BlockPinned        = 9,
    TransferIncomplete = 10,
    TransferFailed     = 11,
    IntegrityMismatch  = 12,
    IntegerOverflow    = 13,
    Unsupported        = 14,
    InternalError      = 15,
};

const char * paged_kv_status_name(PagedKvStatus st);

// Strong handle protecting against ABA / stale-block reuse.
// generation == 0 is always invalid; every alloc/reclaim increments generation (skipping 0).
struct BlockHandle {
    uint32_t id         = std::numeric_limits<uint32_t>::max();
    uint32_t generation = 0;

    bool valid() const { return id != std::numeric_limits<uint32_t>::max() && generation != 0; }
    bool operator==(const BlockHandle & o) const { return id == o.id && generation == o.generation; }
    bool operator!=(const BlockHandle & o) const { return !(*this == o); }
};

// All state-affecting fields required for safe prefix sharing.
// Never uses text equality or hash-only lookup (operator== verifies every field).
struct PrefixIdentity {
    std::string          isolation_domain;
    std::string          model_sha256;
    std::string          tokenizer_sha256;
    std::string          model_revision;
    std::string          arch_kind;
    std::string          rope_config;
    std::string          adapter_id;
    std::string          exec_config;
    ggml_type            type_k     = GGML_TYPE_F16;
    ggml_type            type_v     = GGML_TYPE_F16;
    uint32_t             block_size = 0;
    int32_t              pos_start  = 0;
    uint64_t             compat_digest   = 0;
    uint64_t             geometry_digest = 0;
    std::vector<int32_t> token_ids;

    bool operator==(const PrefixIdentity & o) const;
};

struct PagedKvConfig {
    int64_t     n_layers           = 0;
    int64_t     n_head_kv          = 0;
    int64_t     head_dim_k         = 0;
    int64_t     head_dim_v         = 0;
    int32_t     n_ctx              = 0;
    int32_t     n_seq_max          = 1;
    uint32_t    block_size         = 16;   // runtime-configurable logical block size (never hardcoded globally)
    uint32_t    gpu_blocks         = 0;    // 0 on CPU-only or host-only contexts
    uint32_t    host_blocks        = 0;    // >= 0 host tier blocks (heterogeneous spillover/migration)
    ggml_type   type_k             = GGML_TYPE_F16;
    ggml_type   type_v             = GGML_TYPE_F16;
    bool        kv_offload         = true;
    bool        flash_attn         = true;
    bool        enable_kv_rotation = true;
    bool        use_pinned_host    = true; // use dev host buffer type when GPU supports it
    bool        enable_prefix_cache = true;
    bool        enable_checksums   = false;
    uint32_t    max_cached_blocks  = 0;    // 0 = bounded by total physical slots (never unbounded)
    // Optional heterogeneous per-layer KV geometry & ownership map (#52 + Z4.2 hybrids):
    // kv_source_layer[il]: -1 = owns slab, >=0 = aliases earlier layer's slab, -2 = no KV (recurrent layer).
    std::vector<int64_t> n_head_kv_per_layer;
    std::vector<int64_t> head_dim_k_per_layer;
    std::vector<int64_t> head_dim_v_per_layer;
    std::vector<int32_t> kv_source_layer;
    // Optional per-layer KV dtypes (empty = uniform type_k / type_v across all layers).
    std::vector<ggml_type> type_k_per_layer;
    std::vector<ggml_type> type_v_per_layer;
    // Optional sliding-window page reclamation (enabled safely only when all KV-owning layers are SWA).
    int64_t              sliding_window     = 0;
    std::vector<uint8_t> is_swa_layer;
    bool                 enable_swa_reclaim = false;
    uint64_t             compat_digest = 0;
    std::string model_sha256;
    std::string model_sampled_fingerprint;
    bool        model_identity_verified = true;
    std::string tokenizer_sha256;
    std::string model_revision;
    std::string arch_kind;
    std::string rope_config;
    std::string adapter_id;
    std::string exec_config;
};

// Test-only fault-injection knobs (all off by default; never exposed on production ABI).
struct PagedKvFaultConfig {
    int32_t fail_alloc_on_call       = -1;    // >=0 fails the Nth allocate_block call
    int32_t fail_copy_on_call        = -1;    // >=0 fails the Nth COW/migration copy
    bool    skip_transfer_completion = false; // negative control: leaves migration event incomplete
    bool    force_hash_collision     = false; // negative control: constant hash forces bucket collision
    bool    force_gpu_exhaustion     = false; // simulate GPU slot exhaustion without multi-GB alloc
    int32_t corrupt_block_id         = -1;    // negative control: corrupt block checksum on read check
    bool    bypass_refcount_guard        = false; // test negative control only (used by harness tests)
    bool    force_compat_digest_mismatch = false; // negative control: perturb compat_digest in prefix lookup/fork
};

struct PagedKvStats {
    uint32_t block_size             = 0;
    uint32_t gpu_blocks_total       = 0;
    uint32_t gpu_blocks_used        = 0;
    uint32_t gpu_blocks_pinned      = 0;
    uint32_t host_blocks_total      = 0;
    uint32_t host_blocks_used       = 0;
    uint32_t host_blocks_pinned     = 0;
    uint32_t shared_blocks          = 0;
    uint32_t cached_unreferenced    = 0;
    uint32_t migrating_blocks       = 0;
    uint64_t gpu_bytes_total        = 0;
    uint64_t host_bytes_total       = 0;
    uint64_t logical_kv_bytes       = 0;
    uint64_t physical_kv_bytes_used = 0;
    uint64_t prefix_hits            = 0;
    uint64_t prefix_misses          = 0;
    uint64_t cow_copies             = 0;
    uint64_t cow_bytes              = 0;
    uint64_t cow_failures           = 0;
    uint64_t mig_h2d_count          = 0;
    uint64_t mig_d2h_count          = 0;
    uint64_t mig_bytes              = 0;
    uint64_t mig_failures           = 0;
    uint64_t evictions              = 0;
    uint64_t reclaims               = 0;
    uint64_t alloc_failures         = 0;
    uint64_t hash_collisions        = 0;
    uint64_t active_sequences       = 0;
    uint64_t total_logical_tokens   = 0;
    // Fragmentation & slab-span accounting (internal C++ stats; zero C ABI change).
    uint64_t live_slots             = 0;
    uint64_t span_slots             = 0;
    uint64_t gpu_span_slots         = 0;
    uint64_t host_span_slots        = 0;
    uint32_t reclaimable_blocks     = 0;
    uint64_t swa_blocks_reclaimed   = 0;
    uint64_t compacted_blocks       = 0;
    uint64_t compacted_bytes        = 0;
    double   span_waste_ratio       = 0.0;
};

struct PagedBatchPlan {
    bool                     ok               = false;
    bool                     is_overwrite     = false;
    bool                     overflow         = false;
    bool                     oom              = false;
    bool                     invalid_seq      = false;
    PagedKvStatus            status           = PagedKvStatus::Ok;
    KvTier                   exec_tier        = KvTier::Host;
    int32_t                  active_kv_pad    = 0;
    std::vector<int64_t>     kv_idxs;         // physical slab row indices consumed by ggml_set_rows
    std::vector<int32_t>     seq_ids;
    std::vector<int32_t>     positions;
    std::vector<int32_t>     tokens;
    std::vector<BlockHandle> pinned_blocks;   // exec_pins held until release_exec_pins()
    std::vector<BlockHandle> deferred_releases; // old COW blocks kept alive until commit
    std::vector<BlockHandle> new_allocs;        // newly allocated blocks released on abort
    struct CowBlockCopy {
        uint32_t src_slot = 0;
        uint32_t dst_slot = 0;
        uint32_t n_rows   = 0;
    };
    std::vector<CowBlockCopy> cow_slot_copies;  // physical slot copies for auxiliary slabs (e.g. QSA k-pool)
    bool                     committed     = false;
    bool                     aborted       = false;
    bool                     pins_released = false;
    std::vector<int32_t>     saved_seq_n_used;
    std::vector<uint32_t>    saved_seq_swa_evicted;
    std::vector<std::vector<BlockHandle>> saved_seq_blocks;
    std::vector<std::vector<int32_t>>     saved_seq_tokens;
    std::vector<std::pair<BlockHandle, uint32_t>> saved_block_valid;
    std::string              error;
};

struct PagedBlockInfo {
    BlockHandle handle;
    BlockState  state            = BlockState::Free;
    KvTier      tier             = KvTier::Host;
    uint32_t    slot_index       = 0;
    uint32_t    ref_count        = 0;
    uint32_t    exec_pins        = 0;
    uint32_t    valid_tokens     = 0;
    bool        sealed_prefix    = false;
    bool        migration_active = false;
    bool        has_checksum     = false;
    uint64_t    checksum         = 0;
    uint64_t    last_access_tick = 0;
};

struct PagedAuxMirrorCallbacks {
    void * user_data      = nullptr;
    bool * dirty_flag_out = nullptr;
    bool (*copy_slots)(
        void *        user_data,
        KvTier        tier,
        uint32_t      src_slot,
        uint32_t      dst_slot,
        uint32_t      block_size,
        uint32_t      n_rows,
        std::string * err_out) = nullptr;
    bool (*has_tier_coupled_aux)(void * user_data) = nullptr;
};

struct PagedKvInterleavedPlan {
    bool                  ok                   = false;
    std::string           reason;
    uint64_t              raw_row_bytes        = 0;
    uint64_t              row_stride_bytes     = 0;
    uint64_t              block_bytes          = 0;
    uint64_t              tail_pad_bytes       = 0;
    double                stride_overhead_frac = 0.0;
    std::vector<uint64_t> k_offs;
    std::vector<uint64_t> v_offs;
};

PagedKvInterleavedPlan compute_interleaved_kv_plan(
    const PagedKvConfig &      cfg,
    ggml_backend_buffer_type_t buft,
    uint64_t                   buf_align,
    double                     max_overhead_frac,
    bool                       is_gpu_tier);

class PagedKvCache {
public:
    PagedKvCache() = default;
    ~PagedKvCache();

    PagedKvCache(const PagedKvCache &) = delete;
    PagedKvCache & operator=(const PagedKvCache &) = delete;

    PagedKvStatus allocate(
        ZwaanBufferPool &     pool,
        ggml_backend_dev_t    gpu_device,
        ggml_backend_t        gpu_backend,
        ggml_backend_t        cpu_backend,
        const PagedKvConfig & cfg,
        std::string *         err_out = nullptr);

    // Opt-in GLM Tier-B/C cooperative allocation directly inside GlmElasticCoordinator's physical slab.
    PagedKvStatus allocate_on_glm_slab(
        ZwaanBufferPool &              pool,
        ggml_backend_dev_t             gpu_device,
        ggml_backend_t                 gpu_backend,
        ggml_backend_t                 cpu_backend,
        const PagedKvConfig &          cfg,
        GlmElasticCoordinator &        coord,
        KvTier                         tracked_tier,
        const PagedKvInterleavedPlan & plan,
        std::string *                  err_out = nullptr);

    void destroy();

    bool is_allocated() const { return allocated_; }
    const PagedKvConfig & config() const { return cfg_; }
    uint32_t block_size() const { return cfg_.block_size; }
    uint32_t gpu_blocks_total() const { return cfg_.gpu_blocks; }
    uint32_t host_blocks_total() const { return cfg_.host_blocks; }
    KvTier default_exec_tier() const { return has_gpu_ ? KvTier::Gpu : KvTier::Host; }
    int32_t tier_slot_capacity(KvTier tier) const;
    size_t k_row_bytes() const { return k_row_bytes_; }
    size_t v_row_bytes() const { return v_row_bytes_; }
    size_t k_row_bytes_at(int32_t il) const {
        return (il >= 0 && static_cast<size_t>(il) < k_row_bytes_layer_.size())
            ? k_row_bytes_layer_[static_cast<size_t>(il)] : k_row_bytes_;
    }
    size_t v_row_bytes_at(int32_t il) const {
        return (il >= 0 && static_cast<size_t>(il) < v_row_bytes_layer_.size())
            ? v_row_bytes_layer_[static_cast<size_t>(il)] : v_row_bytes_;
    }
    int32_t kv_source_at(int32_t il) const {
        return (il >= 0 && static_cast<size_t>(il) < cfg_.kv_source_layer.size())
            ? cfg_.kv_source_layer[static_cast<size_t>(il)] : -1;
    }
    bool owns_kv_at(int32_t il) const { return kv_source_at(il) == -1; }
    bool is_latent_layer(int32_t il) const;
    bool has_latent_kv() const { return has_latent_kv_; }
    uint32_t n_latent_layers() const { return n_latent_layers_; }
    uint64_t geometry_digest() const { return geometry_digest_; }
    size_t slab_handle_count(KvTier tier) const;
    uint64_t block_bytes_all_layers() const { return block_bytes_all_layers_; }

    // Test-only fault injection control.
    void set_fault_config(const PagedKvFaultConfig & fc);
    PagedKvFaultConfig fault_config() const;

    ggml_type type_k_at(int32_t il) const {
        if (il >= 0 && static_cast<size_t>(il) < cfg_.type_k_per_layer.size()) {
            return cfg_.type_k_per_layer[static_cast<size_t>(il)];
        }
        return cfg_.type_k;
    }
    ggml_type type_v_at(int32_t il) const {
        if (il >= 0 && static_cast<size_t>(il) < cfg_.type_v_per_layer.size()) {
            return cfg_.type_v_per_layer[static_cast<size_t>(il)];
        }
        return cfg_.type_v;
    }
    bool swa_reclaim_active() const { return swa_reclaim_active_; }
    uint32_t seq_swa_evicted_blocks(int32_t seq_id) const;
    // Rotation tensors (shared across tiers and quantized layers when KV rotation is active).
    ggml_tensor * k_rot() const { return k_rot_; }
    ggml_tensor * v_rot() const { return v_rot_; }
    ggml_tensor * k_rot_at(int32_t il) const { return ggml_is_quantized(type_k_at(il)) ? k_rot_ : nullptr; }
    ggml_tensor * v_rot_at(int32_t il) const { return ggml_is_quantized(type_v_at(il)) ? v_rot_ : nullptr; }
    int32_t n_rot_k() const { return n_rot_k_; }
    int32_t n_rot_v() const { return n_rot_v_; }

    // Direct per-layer slab tensors & read views for compute graph construction.
    ggml_tensor * k_layer(int32_t il, KvTier tier) const;
    ggml_tensor * v_layer(int32_t il, KvTier tier) const;
    ggml_tensor * build_k_read_view(ggml_context * ctx, int32_t il, KvTier tier, int32_t n_kv) const;
    ggml_tensor * build_v_read_view(ggml_context * ctx, int32_t il, KvTier tier, int32_t n_kv) const;

    // Sequence lifecycle & isolation domain control.
    PagedKvStatus create_seq(int32_t requested_seq_id, int32_t & out_seq_id, std::string * err_out = nullptr);
    PagedKvStatus destroy_seq(int32_t seq_id, std::string * err_out = nullptr);
    PagedKvStatus reset_seq(int32_t seq_id, std::string * err_out = nullptr);
    PagedKvStatus set_seq_isolation_domain(int32_t seq_id, const std::string & domain, std::string * err_out = nullptr);
    std::string   seq_isolation_domain(int32_t seq_id) const;
    bool          is_seq_active(int32_t seq_id) const;
    int32_t       seq_n_used(int32_t seq_id) const;
    int32_t       seq_pos_max(int32_t seq_id) const;

    // Low-level block ownership API (Z2.1).
    PagedKvStatus allocate_block(KvTier tier, BlockHandle & out_h, std::string * err_out = nullptr);
    PagedKvStatus retain_block(BlockHandle h, std::string * err_out = nullptr);
    PagedKvStatus release_block(BlockHandle h, std::string * err_out = nullptr);
    PagedKvStatus pin_block(BlockHandle h, std::string * err_out = nullptr);
    PagedKvStatus unpin_block(BlockHandle h, std::string * err_out = nullptr);
    PagedKvStatus inspect_block(BlockHandle h, PagedBlockInfo & out_info) const;
    PagedKvStatus resolve_position(int32_t seq_id, int32_t pos, KvTier & out_tier, int64_t & out_phys_slot, BlockHandle * out_h = nullptr) const;
    uint32_t      reclaim_unused_blocks(KvTier tier, uint32_t max_count = std::numeric_limits<uint32_t>::max());
    // Reclaims whole logical blocks strictly outside the sliding window (pos + block_size <= max_pos - swa_window)
    // when pure-SWA reclamation is active and blocks are unpinned & non-migrating.
    uint32_t      reclaim_swa_blocks(int32_t seq_id = -1);
    // Safe unpinned idle tail-trim / hole compaction preserving all BlockHandles, refs, and seals.
    PagedKvStatus compact_tier(
        KvTier        tier,
        uint32_t      max_moves = std::numeric_limits<uint32_t>::max(),
        uint32_t *    out_moved = nullptr,
        std::string * err_out   = nullptr);

    // Prefix sharing, sealing & COW (Z2.2).
    PagedKvStatus can_seal_seq_prefix(int32_t seq_id, int32_t prefix_len, std::string * err_out = nullptr) const;
    PagedKvStatus seal_seq_prefix(int32_t seq_id, int32_t prefix_len, std::string * err_out = nullptr);
    PagedKvStatus fork_seq_prefix(int32_t src_seq_id, int32_t dst_seq_id, int32_t prefix_len, int32_t & out_reused_tokens, std::string * err_out = nullptr);
    PagedKvStatus attach_cached_prefix(int32_t seq_id, const std::vector<int32_t> & tokens, int32_t & out_reused_tokens, std::string * err_out = nullptr);
    PagedKvStatus ensure_writable_block(int32_t seq_id, uint32_t logical_block_idx, BlockHandle & out_h, std::string * err_out = nullptr);

    // Auxiliary slot-indexed slab mirror hook (e.g. QSA k-pool synced on COW, compaction, and tier moves).
    void set_aux_mirror(const PagedAuxMirrorCallbacks & cb);
    bool set_coordinated_aux_cross_tier(bool enabled);

    // Opt-in GLM Tier-B/C elastic coordinator hook (zero overhead when nullptr / default OFF).
    void set_glm_coordinator(GlmElasticCoordinator * coord, KvTier tracked_tier = KvTier::Gpu);
    GlmElasticCoordinator * glm_coordinator() const;
    const void * slab_base_ptr(KvTier tier) const;
    uint64_t     graph_layout_fingerprint(KvTier tier) const;

    // Heterogeneous residency & explicit migration (Z2.3).
    PagedKvStatus migrate_block(BlockHandle h, KvTier dst_tier, bool async_transfer, std::string * err_out = nullptr);
    PagedKvStatus complete_migration(BlockHandle h, std::string * err_out = nullptr);
    PagedKvStatus migrate_seq(int32_t seq_id, KvTier dst_tier, bool async_transfer, std::string * err_out = nullptr);
    bool          has_other_seq_tier_mismatch(int32_t seq_id, KvTier target_tier) const;
    bool          seq_block_tiers(int32_t seq_id, std::vector<std::pair<BlockHandle, KvTier>> & out) const;
    PagedKvStatus restore_block_tiers(const std::vector<std::pair<BlockHandle, KvTier>> & saved, std::string * err_out = nullptr);
    PagedKvStatus verify_block_integrity(BlockHandle h, std::string * err_out = nullptr) const;
    uint64_t      compute_block_checksum(BlockHandle h) const;

    // Transactional batch write / rollback / exec pinning (Z2.5).
    PagedKvStatus prepare_batch_write(
        const int32_t * tokens,
        const int32_t * seq_ids,
        const int32_t * positions,
        size_t          n_tokens,
        KvTier          exec_tier,
        PagedBatchPlan & plan);
    void commit_batch_write(PagedBatchPlan & plan);
    void abort_batch_write(PagedBatchPlan & plan);
    void release_exec_pins(PagedBatchPlan & plan);
    PagedKvStatus rollback_seq_range(int32_t seq_id, int32_t pos_min, int32_t pos_max, std::string * err_out = nullptr);

    // Differential & boundary probe helpers.
    bool copy_block_k_to_host(BlockHandle h, int32_t il, std::vector<uint8_t> & out) const;
    bool copy_block_v_to_host(BlockHandle h, int32_t il, std::vector<uint8_t> & out) const;
    bool write_block_k_from_host(BlockHandle h, int32_t il, const std::vector<uint8_t> & src);
    bool write_block_v_from_host(BlockHandle h, int32_t il, const std::vector<uint8_t> & src);
    std::vector<BlockHandle> seq_block_handles(int32_t seq_id) const;
    // Single-lock physical slot snapshot for a sequence's logical blocks (UINT32_MAX on invalid handle).
    bool seq_block_slots(int32_t seq_id, std::vector<uint32_t> & out_slots) const;
    PagedKvStats stats() const;
    uint64_t     layout_epoch() const { std::lock_guard<std::mutex> lk(mu_); return layout_epoch_; }
    bool check_invariants(std::string * err_out = nullptr) const;

private:
    struct BlockEntry {
        uint32_t       generation        = 1;
        BlockState     state             = BlockState::Free;
        KvTier         tier              = KvTier::Host;
        uint32_t       slot_index        = 0;
        uint32_t       ref_count         = 0;
        uint32_t       exec_pins         = 0;
        uint32_t       valid_tokens      = 0;
        bool           sealed_prefix     = false;
        bool           has_prefix_key    = false;
        bool           has_checksum      = false;
        uint64_t       prefix_hash       = 0;
        uint32_t       prev_block_id     = std::numeric_limits<uint32_t>::max();
        uint32_t       prev_block_gen    = 0;
        PrefixIdentity prefix_key;
        uint64_t       checksum          = 0;
        uint64_t       last_access_tick  = 0;
        // Pending migration transaction state (only valid when state == BlockState::Migrating).
        BlockState           mig_prev_state   = BlockState::Free;
        KvTier               mig_dst_tier     = KvTier::Host;
        uint32_t             mig_dst_slot     = 0;
        ggml_backend_event_t mig_event        = nullptr;
        bool                 mig_pending      = false;
        GlmChunkHandle       glm_chunk{};
        GlmChunkHandle       mig_dst_glm_chunk{};
    };

    struct SeqState {
        bool                     active             = false;
        uint32_t                 seq_gen            = 1;
        int32_t                  n_used             = 0;
        uint32_t                 swa_evicted_blocks = 0;
        std::string              isolation_domain;
        std::vector<int32_t>     token_ids;
        std::vector<BlockHandle> blocks;
    };

    struct TierSlab {
        uint32_t                   total_blocks     = 0;
        std::vector<bool>          slot_used;
        std::vector<uint32_t>      free_slots;
        std::vector<ggml_tensor *> k_layers;
        std::vector<ggml_tensor *> v_layers;
        std::vector<BufferHandle>  handles;
        uint64_t                   total_bytes      = 0;
        bool                       external_glm_slab = false;
        bool                       interleaved_glm   = false;
        uint64_t                   row_stride_bytes  = 0;
    };

    // Internal unlocked helpers (callers hold mu_).
    BlockEntry *  lookup_block_locked(BlockHandle h, PagedKvStatus & st_out);
    const BlockEntry * lookup_block_locked(BlockHandle h, PagedKvStatus & st_out) const;
    PagedKvStatus alloc_tier_slot_locked(KvTier tier, uint32_t & out_slot);
    void          free_tier_slot_locked(KvTier tier, uint32_t slot);
    uint32_t      reclaim_unused_locked(KvTier tier, uint32_t max_count);
    uint32_t      reclaim_swa_blocks_locked(int32_t seq_id);
    uint64_t      block_bytes_for_entry_locked(const BlockEntry & b) const;
    PagedKvStatus allocate_block_locked(KvTier tier, BlockHandle & out_h, std::string * err_out);
    PagedKvStatus release_block_locked(BlockHandle h, std::string * err_out);
    PagedKvStatus evict_or_demote_for_tier_locked(KvTier target_tier, std::string * err_out);
    PagedKvStatus copy_all_layers_locked(KvTier src_tier, uint32_t src_slot, KvTier dst_tier, uint32_t dst_slot, uint32_t n_rows, bool async_transfer, ggml_backend_event_t * out_event, std::string * err_out);
    PagedKvStatus can_seal_seq_prefix_locked(int32_t seq_id, int32_t prefix_len, std::string * err_out) const;
    PagedKvStatus seal_block_locked(
        BlockHandle            h,
        const PrefixIdentity & id,
        std::string *          err_out,
        BlockHandle            prev_h = {},
        uint64_t               chained_hash = 0,
        bool                   use_chained_hash = false);
    bool          try_get_slab_offset_locked(KvTier tier, uint32_t slot, int32_t il, bool is_k, size_t & out_off, size_t & out_bytes) const;
    void          unindex_prefix_locked(uint32_t block_id);
    uint64_t      hash_meta_base_locked(const PrefixIdentity & id) const;
    uint64_t      hash_chain_step_locked(uint64_t prev_hash, int32_t pos_start, const int32_t * tokens, uint32_t n_valid) const;
    uint64_t      hash_prefix_locked(const PrefixIdentity & id) const;
    PrefixIdentity make_block_prefix_id_locked(int32_t seq_id, uint32_t logical_blk, uint32_t n_valid) const;
    uint64_t      compute_checksum_locked(const BlockEntry & b) const;
    void          release_seq_blocks_locked(SeqState & s);
    PagedKvStatus ensure_writable_locked(int32_t seq_id, uint32_t logical_blk, BlockHandle & out_h, std::string * err_out);
    PagedKvStatus migrate_block_locked(BlockHandle h, KvTier dst_tier, bool async_transfer, std::string * err_out);
    PagedKvStatus complete_migration_locked(BlockHandle h, std::string * err_out);
    bool          has_tier_coupled_aux_locked() const;
    bool          mirror_aux_slots_locked(KvTier tier, uint32_t src_slot, uint32_t dst_slot, uint32_t n_rows, std::string * err_out);
    TierSlab &       slab(KvTier t) { return t == KvTier::Gpu ? gpu_slab_ : host_slab_; }
    const TierSlab & slab(KvTier t) const { return t == KvTier::Gpu ? gpu_slab_ : host_slab_; }
    std::string      default_private_domain(int32_t seq_id, uint32_t seq_gen) const;
    void             refresh_stats_locked(PagedKvStats & out) const;
    void             destroy_locked();
    bool             glm_acquire_slot_lease_locked(KvTier tier, uint32_t slot, int32_t seq_id, GlmChunkHandle & out_ch, std::string * err_out);
    void             glm_release_chunk_locked(GlmChunkHandle & ch);
    bool             glm_on_alloc_block_locked(KvTier tier, uint32_t slot, int32_t seq_id, BlockEntry & b, std::string * err_out);
    void             glm_on_free_block_locked(BlockEntry & b);
    void             glm_on_promote_shared_locked(BlockEntry & b);
    void             glm_on_pin_locked(BlockEntry & b, bool pin);
    void             glm_on_migrating_locked(BlockEntry & b, bool migrating);
    void             glm_on_destroy_all_locked();

    mutable std::mutex   mu_;
    ZwaanBufferPool *    pool_         = nullptr;
    ggml_backend_dev_t   gpu_dev_      = nullptr;
    ggml_backend_t       gpu_backend_  = nullptr;
    ggml_backend_t       cpu_backend_  = nullptr;
    ggml_context *       ggml_ctx_     = nullptr;
    PagedKvConfig        cfg_{};
    PagedKvFaultConfig   fault_{};
    bool                 allocated_    = false;
    bool                 has_gpu_      = false;
    bool                 swa_reclaim_active_ = false;
    bool                 has_latent_kv_ = false;
    uint32_t             n_latent_layers_ = 0;
    uint64_t             geometry_digest_ = 0;
    size_t               k_row_bytes_  = 0;
    size_t               v_row_bytes_  = 0;
    uint64_t             row_bytes_all_layers_ = 0;
    std::vector<size_t>  k_row_bytes_layer_;
    std::vector<size_t>  v_row_bytes_layer_;
    uint64_t             block_bytes_all_layers_ = 0;
    uint64_t             tick_         = 1;
    uint64_t             layout_epoch_ = 1;
    uint64_t             allocation_generation_ = 0;
    int32_t              alloc_calls_  = 0;
    int32_t              copy_calls_   = 0;

    TierSlab             gpu_slab_;
    TierSlab             host_slab_;
    std::vector<BufferHandle> rot_handles_;
    ggml_tensor *        k_rot_        = nullptr;
    ggml_tensor *        v_rot_        = nullptr;
    int32_t              n_rot_k_      = 0;
    int32_t              n_rot_v_      = 0;

    std::vector<BlockEntry> blocks_;
    std::vector<uint32_t>   free_block_ids_;
    std::vector<SeqState>   seqs_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> prefix_index_;
    PagedKvStats            counters_{};
    PagedAuxMirrorCallbacks aux_mirror_{};
    bool                    coordinated_aux_cross_tier_ = false;
    GlmElasticCoordinator * glm_coord_        = nullptr;
    KvTier                  glm_tracked_tier_ = KvTier::Gpu;
};

struct ScopedCoordinatedAuxCrossTier {
    PagedKvCache & cache;
    bool           prev = false;
    explicit ScopedCoordinatedAuxCrossTier(PagedKvCache & c)
        : cache(c), prev(c.set_coordinated_aux_cross_tier(true)) {}
    ~ScopedCoordinatedAuxCrossTier() { cache.set_coordinated_aux_cross_tier(prev); }
    ScopedCoordinatedAuxCrossTier(const ScopedCoordinatedAuxCrossTier &) = delete;
    ScopedCoordinatedAuxCrossTier & operator=(const ScopedCoordinatedAuxCrossTier &) = delete;
};

// Overflow-safe validation & latent/asymmetric geometry helpers shared by runner & tests.
bool validate_paged_kv_config(const PagedKvConfig & cfg, bool has_gpu_device, std::string * err_out);
bool paged_kv_layer_is_latent(const PagedKvConfig & cfg, int64_t il);
uint64_t compute_paged_kv_geometry_digest(const PagedKvConfig & cfg);
bool validate_paged_kv_latent_geometry(const PagedKvConfig & cfg, uint32_t * out_latent_count, std::string * err_out);
void fill_state_compat_kv_geometry(const PagedKvConfig & cfg, StateCompatDescriptor & desc);

} // namespace zwaan::native
