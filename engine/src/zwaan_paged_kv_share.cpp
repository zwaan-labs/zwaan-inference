// Zwaan Native Heterogeneous Paged KV Cache — Prefix Sharing, COW,
// Heterogeneous Migration & Transactional Batch Execution (Z2.2, Z2.3, Z2.5).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_paged_kv.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace zwaan::native {

namespace {

inline bool set_err(std::string * err_out, const std::string & msg) {
    if (err_out) { *err_out = msg; }
    return false;
}

inline uint64_t hash_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

inline uint64_t hash_bytes(uint64_t h, const void * data, size_t len) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return hash_mix(h, len);
}

inline uint64_t hash_str(uint64_t h, const std::string & s) {
    return hash_bytes(h, s.data(), s.size());
}

} // namespace

bool PrefixIdentity::operator==(const PrefixIdentity & o) const {
    return isolation_domain == o.isolation_domain
        && model_sha256     == o.model_sha256
        && tokenizer_sha256 == o.tokenizer_sha256
        && model_revision   == o.model_revision
        && arch_kind        == o.arch_kind
        && rope_config      == o.rope_config
        && adapter_id       == o.adapter_id
        && exec_config      == o.exec_config
        && type_k           == o.type_k
        && type_v           == o.type_v
        && block_size       == o.block_size
        && pos_start        == o.pos_start
        && compat_digest    == o.compat_digest
        && geometry_digest  == o.geometry_digest
        && token_ids        == o.token_ids;
}

uint64_t PagedKvCache::hash_meta_base_locked(const PrefixIdentity & id) const {
    if (fault_.force_hash_collision) {
        return 0xC0111DE5ULL;
    }
    uint64_t h = 14695981039346656037ULL;
    h = hash_str(h, id.isolation_domain);
    h = hash_str(h, id.model_sha256);
    h = hash_str(h, id.tokenizer_sha256);
    h = hash_str(h, id.model_revision);
    h = hash_str(h, id.arch_kind);
    h = hash_str(h, id.rope_config);
    h = hash_str(h, id.adapter_id);
    h = hash_str(h, id.exec_config);
    h = hash_mix(h, static_cast<uint64_t>(id.type_k));
    h = hash_mix(h, static_cast<uint64_t>(id.type_v));
    h = hash_mix(h, id.block_size);
    h = hash_mix(h, id.compat_digest);
    h = hash_mix(h, id.geometry_digest);
    return h;
}

uint64_t PagedKvCache::hash_chain_step_locked(
        uint64_t        prev_hash,
        int32_t         pos_start,
        const int32_t * tokens,
        uint32_t        n_valid) const {
    if (fault_.force_hash_collision) {
        return 0xC0111DE5ULL;
    }
    uint64_t h = hash_mix(prev_hash, static_cast<uint64_t>(static_cast<uint32_t>(pos_start)));
    h = hash_mix(h, n_valid);
    if (tokens && n_valid > 0) {
        h = hash_bytes(h, tokens, static_cast<size_t>(n_valid) * sizeof(int32_t));
    } else {
        h = hash_mix(h, 0);
    }
    return h;
}

uint64_t PagedKvCache::hash_prefix_locked(const PrefixIdentity & id) const {
    if (fault_.force_hash_collision) {
        return 0xC0111DE5ULL;
    }
    return hash_chain_step_locked(
        hash_meta_base_locked(id),
        id.pos_start,
        id.token_ids.empty() ? nullptr : id.token_ids.data(),
        static_cast<uint32_t>(id.token_ids.size()));
}

PrefixIdentity PagedKvCache::make_block_prefix_id_locked(int32_t seq_id, uint32_t logical_blk, uint32_t n_valid) const {
    const SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    PrefixIdentity id;
    id.isolation_domain = sq.isolation_domain.empty() ? default_private_domain(seq_id, sq.seq_gen) : sq.isolation_domain;
    id.model_sha256     = cfg_.model_sha256;
    id.tokenizer_sha256 = cfg_.tokenizer_sha256;
    id.model_revision   = cfg_.model_revision;
    id.arch_kind        = cfg_.arch_kind;
    id.rope_config      = cfg_.rope_config;
    id.adapter_id       = cfg_.adapter_id;
    id.exec_config      = cfg_.exec_config;
    id.type_k           = cfg_.type_k;
    id.type_v           = cfg_.type_v;
    id.block_size       = cfg_.block_size;
    id.pos_start        = static_cast<int32_t>(logical_blk * cfg_.block_size);
    id.compat_digest    = fault_.force_compat_digest_mismatch ? (cfg_.compat_digest ^ 1ULL) : cfg_.compat_digest;
    id.geometry_digest  = geometry_digest_;
    // Z10B-02 (P4): store only this block's token slice [pos_start, pos_start + n_valid);
    // full-prefix lineage is bound via (prev_block_id, prev_block_gen) and chained hash -> O(B * bs).
    const size_t beg_tok = std::min<size_t>(sq.token_ids.size(), static_cast<size_t>(id.pos_start));
    const size_t end_tok = std::min<size_t>(sq.token_ids.size(), beg_tok + n_valid);
    id.token_ids.assign(
        sq.token_ids.begin() + static_cast<std::ptrdiff_t>(beg_tok),
        sq.token_ids.begin() + static_cast<std::ptrdiff_t>(end_tok));
    return id;
}

PagedKvStatus PagedKvCache::copy_all_layers_locked(
        KvTier                 src_tier,
        uint32_t               src_slot,
        KvTier                 dst_tier,
        uint32_t               dst_slot,
        uint32_t               n_rows,
        bool                   async_transfer,
        ggml_backend_event_t * out_event,
        std::string *          err_out) {
    if (out_event) { *out_event = nullptr; }
    if (n_rows == 0) { return PagedKvStatus::Ok; }
    if (n_rows > cfg_.block_size) {
        set_err(err_out, "copy n_rows exceeds block_size");
        return PagedKvStatus::InvalidArgument;
    }
    const int32_t copy_idx = copy_calls_++;
    if (fault_.fail_copy_on_call >= 0 && copy_idx == fault_.fail_copy_on_call) {
        set_err(err_out, "injected KV copy/transfer failure");
        return PagedKvStatus::TransferFailed;
    }

    const TierSlab & src = slab(src_tier);
    const TierSlab & dst = slab(dst_tier);
    if (src_slot >= src.total_blocks || dst_slot >= dst.total_blocks) {
        set_err(err_out, "KV copy slot index out of bounds");
        return PagedKvStatus::InvalidArgument;
    }
    const bool use_gpu_stream = (src_tier == KvTier::Gpu || dst_tier == KvTier::Gpu) && gpu_backend_ != nullptr;

    // Fast path: same-tier interleaved GLM slab copies a whole block contiguously across all layers.
    if (src.interleaved_glm && dst.interleaved_glm && src_tier == dst_tier &&
        src.row_stride_bytes == dst.row_stride_bytes && glm_coord_ && glm_coord_->is_bipolar_physical()) {
        const size_t blk_b = static_cast<size_t>(cfg_.block_size) * static_cast<size_t>(src.row_stride_bytes);
        const size_t copy_b = static_cast<size_t>(n_rows) * static_cast<size_t>(src.row_stride_bytes);
        const size_t s_off = static_cast<size_t>(src_slot) * blk_b;
        const size_t d_off = static_cast<size_t>(dst_slot) * blk_b;
        uint8_t * base = glm_coord_->slab_base_ptr();
        if (src_tier == KvTier::Host) {
            if (s_off != d_off && base) { std::memcpy(base + d_off, base + s_off, copy_b); }
        } else if (gpu_backend_ && glm_coord_->slab_buffer()) {
            std::vector<uint8_t> meta(ggml_tensor_overhead() * 4 + 256);
            ggml_init_params gp{ meta.size(), meta.data(), true };
            ggml_context * tmp_ctx = ggml_init(gp);
            if (!tmp_ctx) {
                set_err(err_out, "ggml_init failed for interleaved GLM GPU->GPU block copy");
                return PagedKvStatus::OutOfMemory;
            }
            ggml_tensor * st1 = ggml_new_tensor_1d(tmp_ctx, GGML_TYPE_I8, static_cast<int64_t>(copy_b));
            ggml_tensor * dt1 = ggml_new_tensor_1d(tmp_ctx, GGML_TYPE_I8, static_cast<int64_t>(copy_b));
            ggml_backend_tensor_alloc(glm_coord_->slab_buffer(), st1, base + s_off);
            ggml_backend_tensor_alloc(glm_coord_->slab_buffer(), dt1, base + d_off);
            ggml_backend_tensor_copy_async(gpu_backend_, gpu_backend_, st1, dt1);
            ggml_free(tmp_ctx);
        }
    } else
    for (int32_t il = 0; il < static_cast<int32_t>(cfg_.n_layers); ++il) {
        if (!owns_kv_at(il)) { continue; }
        for (int is_v = 0; is_v < 2; ++is_v) {
            const bool is_k = (is_v == 0);
            if (!is_k && v_row_bytes_at(il) == 0) { continue; }
            size_t src_off = 0, src_full = 0, dst_off = 0, dst_full = 0;
            if (!try_get_slab_offset_locked(src_tier, src_slot, il, is_k, src_off, src_full) ||
                !try_get_slab_offset_locked(dst_tier, dst_slot, il, is_k, dst_off, dst_full)) {
                set_err(err_out, "KV copy offset overflow");
                return PagedKvStatus::IntegerOverflow;
            }
            const size_t row_bytes = is_k ? k_row_bytes_at(il) : v_row_bytes_at(il);
            const size_t nbytes = static_cast<size_t>(n_rows) * row_bytes;
            ggml_tensor * st = is_k ? src.k_layers[static_cast<size_t>(il)] : src.v_layers[static_cast<size_t>(il)];
            ggml_tensor * dt = is_k ? dst.k_layers[static_cast<size_t>(il)] : dst.v_layers[static_cast<size_t>(il)];
            if (!st || !dt) {
                set_err(err_out, "KV copy tensor missing for owned slab");
                return PagedKvStatus::InternalError;
            }

            if (src.interleaved_glm || dst.interleaved_glm) {
                const size_t s_stride = st->nb[1];
                const size_t d_stride = dt->nb[1];
                if (src_tier == KvTier::Host && dst_tier == KvTier::Host) {
                    for (uint32_t r = 0; r < n_rows; ++r) {
                        const uint8_t * sp = static_cast<const uint8_t *>(st->data) + src_off + static_cast<size_t>(r) * s_stride;
                        uint8_t *       dp = static_cast<uint8_t *>(dt->data) + dst_off + static_cast<size_t>(r) * d_stride;
                        if (sp != dp) { std::memcpy(dp, sp, row_bytes); }
                    }
                } else if (src_tier == KvTier::Host && dst_tier == KvTier::Gpu) {
                    for (uint32_t r = 0; r < n_rows; ++r) {
                        const uint8_t * sp = static_cast<const uint8_t *>(st->data) + src_off + static_cast<size_t>(r) * s_stride;
                        const size_t doff = dst_off + static_cast<size_t>(r) * d_stride;
                        if (async_transfer && gpu_backend_) {
                            ggml_backend_tensor_set_async(gpu_backend_, dt, sp, doff, row_bytes);
                        } else {
                            ggml_backend_tensor_set(dt, sp, doff, row_bytes);
                        }
                    }
                } else if (src_tier == KvTier::Gpu && dst_tier == KvTier::Host) {
                    for (uint32_t r = 0; r < n_rows; ++r) {
                        uint8_t * dp = static_cast<uint8_t *>(dt->data) + dst_off + static_cast<size_t>(r) * d_stride;
                        const size_t soff = src_off + static_cast<size_t>(r) * s_stride;
                        if (async_transfer && gpu_backend_) {
                            ggml_backend_tensor_get_async(gpu_backend_, st, dp, soff, row_bytes);
                        } else {
                            ggml_backend_tensor_get(st, dp, soff, row_bytes);
                        }
                    }
                } else if (gpu_backend_) {
                    std::vector<uint8_t> meta(ggml_tensor_overhead() * 4 + 256);
                    ggml_init_params gp{ meta.size(), meta.data(), true };
                    ggml_context * tmp_ctx = ggml_init(gp);
                    if (!tmp_ctx) {
                        set_err(err_out, "ggml_init failed for GPU->GPU interleaved view copy");
                        return PagedKvStatus::OutOfMemory;
                    }
                    ggml_tensor * sv = ggml_view_2d(tmp_ctx, st, st->ne[0], static_cast<int64_t>(n_rows), s_stride, src_off);
                    ggml_tensor * dv = ggml_view_2d(tmp_ctx, dt, dt->ne[0], static_cast<int64_t>(n_rows), d_stride, dst_off);
                    ggml_backend_tensor_copy_async(gpu_backend_, gpu_backend_, sv, dv);
                    ggml_free(tmp_ctx);
                }
            } else if (src_tier == KvTier::Host && dst_tier == KvTier::Host) {
                const uint8_t * sp = static_cast<const uint8_t *>(st->data) + src_off;
                uint8_t *       dp = static_cast<uint8_t *>(dt->data) + dst_off;
                if (sp != dp) { std::memcpy(dp, sp, nbytes); }
            } else if (src_tier == KvTier::Host && dst_tier == KvTier::Gpu) {
                const uint8_t * sp = static_cast<const uint8_t *>(st->data) + src_off;
                if (async_transfer && gpu_backend_) {
                    ggml_backend_tensor_set_async(gpu_backend_, dt, sp, dst_off, nbytes);
                } else {
                    ggml_backend_tensor_set(dt, sp, dst_off, nbytes);
                }
            } else if (src_tier == KvTier::Gpu && dst_tier == KvTier::Host) {
                uint8_t * dp = static_cast<uint8_t *>(dt->data) + dst_off;
                if (async_transfer && gpu_backend_) {
                    ggml_backend_tensor_get_async(gpu_backend_, st, dp, src_off, nbytes);
                } else {
                    ggml_backend_tensor_get(st, dp, src_off, nbytes);
                }
            } else {
                // Gpu -> Gpu copy via temporary lightweight 2D tensor views on gpu_backend_.
                if (gpu_backend_) {
                    std::vector<uint8_t> meta(ggml_tensor_overhead() * 4 + 256);
                    ggml_init_params gp{ meta.size(), meta.data(), true };
                    ggml_context * tmp_ctx = ggml_init(gp);
                    if (!tmp_ctx) {
                        set_err(err_out, "ggml_init failed for GPU->GPU view copy");
                        return PagedKvStatus::OutOfMemory;
                    }
                    ggml_tensor * sv = ggml_view_2d(tmp_ctx, st, st->ne[0], static_cast<int64_t>(n_rows), st->nb[1], src_off);
                    ggml_tensor * dv = ggml_view_2d(tmp_ctx, dt, dt->ne[0], static_cast<int64_t>(n_rows), dt->nb[1], dst_off);
                    ggml_backend_tensor_copy_async(gpu_backend_, gpu_backend_, sv, dv);
                    ggml_free(tmp_ctx);
                } else {
                    std::vector<uint8_t> bounce(nbytes);
                    ggml_backend_tensor_get(st, bounce.data(), src_off, nbytes);
                    ggml_backend_tensor_set(dt, bounce.data(), dst_off, nbytes);
                }
            }
        }
    }

    if (use_gpu_stream) {
        if (async_transfer && out_event && gpu_dev_) {
            ggml_backend_event_t ev = ggml_backend_event_new(gpu_dev_);
            if (ev) {
                ggml_backend_event_record(ev, gpu_backend_);
                *out_event = ev;
            } else {
                ggml_backend_synchronize(gpu_backend_);
            }
        } else if (!async_transfer || (src_tier == KvTier::Gpu && dst_tier == KvTier::Gpu)) {
            ggml_backend_synchronize(gpu_backend_);
        }
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::seal_block_locked(
        BlockHandle            h,
        const PrefixIdentity & id,
        std::string *          err_out,
        BlockHandle            prev_h,
        uint64_t               chained_hash,
        bool                   use_chained_hash) {
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->state == BlockState::Migrating && b->mig_pending) {
        set_err(err_out, "cannot seal block while migration is incomplete");
        return PagedKvStatus::TransferIncomplete;
    }
    const uint32_t exp_prev_id  = prev_h.valid() ? prev_h.id : std::numeric_limits<uint32_t>::max();
    const uint32_t exp_prev_gen = prev_h.valid() ? prev_h.generation : 0u;
    if (b->sealed_prefix && b->has_prefix_key) {
        // Already sealed; preserve immutable key and parent lineage if identical, otherwise reject conflict.
        if (!(b->prefix_key == id) || b->prev_block_id != exp_prev_id || b->prev_block_gen != exp_prev_gen) {
            set_err(err_out, "block already sealed with different prefix identity");
            return PagedKvStatus::InvalidArgument;
        }
        return PagedKvStatus::Ok;
    }
    b->state = BlockState::SharedImmutable;
    b->sealed_prefix = true;
    glm_on_promote_shared_locked(*b);
    if (cfg_.enable_checksums) {
        b->checksum = compute_checksum_locked(*b);
        b->has_checksum = true;
    }
    if (cfg_.enable_prefix_cache) {
        unindex_prefix_locked(h.id);
        b->prefix_key = id;
        b->prev_block_id = exp_prev_id;
        b->prev_block_gen = exp_prev_gen;
        b->prefix_hash = use_chained_hash ? chained_hash : hash_prefix_locked(id);
        b->has_prefix_key = true;
        prefix_index_[b->prefix_hash].push_back(h.id);
    }
    b->last_access_tick = ++tick_;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::can_seal_seq_prefix_locked(int32_t seq_id, int32_t prefix_len, std::string * err_out) const {
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    const SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    if (prefix_len < 0 || prefix_len > sq.n_used) {
        set_err(err_out, "prefix_len out of sequence bounds");
        return PagedKvStatus::InvalidArgument;
    }
    if (prefix_len == 0) { return PagedKvStatus::Ok; }
    if (sq.swa_evicted_blocks > 0) {
        set_err(err_out, "cannot seal prefix across SWA-evicted window");
        return PagedKvStatus::InvalidArgument;
    }

    const uint32_t n_blocks = (static_cast<uint32_t>(prefix_len) + cfg_.block_size - 1u) / cfg_.block_size;
    for (uint32_t lb = 0; lb < n_blocks; ++lb) {
        const uint32_t b_start = lb * cfg_.block_size;
        const uint32_t n_valid = std::min<uint32_t>(cfg_.block_size, static_cast<uint32_t>(prefix_len) - b_start);
        const BlockHandle h = sq.blocks[lb];
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(h, st);
        if (!b) {
            set_err(err_out, paged_kv_status_name(st));
            return st;
        }
        if (b->state == BlockState::Migrating && b->mig_pending) {
            set_err(err_out, "cannot seal block while migration is incomplete");
            return PagedKvStatus::TransferIncomplete;
        }
        if (b->valid_tokens < n_valid) {
            set_err(err_out, "block valid_tokens smaller than requested seal prefix");
            return PagedKvStatus::InvalidArgument;
        }
        const bool is_full = (n_valid == cfg_.block_size);
        if (!is_full && b->valid_tokens != n_valid) {
            set_err(err_out, "cannot seal strict sub-range inside a longer partial block");
            return PagedKvStatus::InvalidArgument;
        }
        if (b->sealed_prefix && b->has_prefix_key) {
            const BlockHandle prev_h = (lb == 0) ? BlockHandle{} : sq.blocks[lb - 1];
            const uint32_t exp_prev_id  = prev_h.valid() ? prev_h.id : std::numeric_limits<uint32_t>::max();
            const uint32_t exp_prev_gen = prev_h.valid() ? prev_h.generation : 0u;
            const PrefixIdentity pid = make_block_prefix_id_locked(seq_id, lb, n_valid);
            if (!(b->prefix_key == pid) || b->prev_block_id != exp_prev_id || b->prev_block_gen != exp_prev_gen) {
                set_err(err_out, "block already sealed with different prefix identity");
                return PagedKvStatus::InvalidArgument;
            }
        }
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::can_seal_seq_prefix(int32_t seq_id, int32_t prefix_len, std::string * err_out) const {
    std::lock_guard<std::mutex> lk(mu_);
    return can_seal_seq_prefix_locked(seq_id, prefix_len, err_out);
}

PagedKvStatus PagedKvCache::seal_seq_prefix(int32_t seq_id, int32_t prefix_len, std::string * err_out) {
    // Two-phase validation under a single lock before mutating any block so failure never leaves partial seals.
    std::lock_guard<std::mutex> lk(mu_);
    const PagedKvStatus pre = can_seal_seq_prefix_locked(seq_id, prefix_len, err_out);
    if (pre != PagedKvStatus::Ok || prefix_len == 0) { return pre; }
    const SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    const uint32_t n_blocks = (static_cast<uint32_t>(prefix_len) + cfg_.block_size - 1u) / cfg_.block_size;
    uint64_t prev_hash = 0;
    BlockHandle prev_h{};
    for (uint32_t lb = 0; lb < n_blocks; ++lb) {
        const uint32_t b_start = lb * cfg_.block_size;
        const uint32_t n_valid = std::min<uint32_t>(cfg_.block_size, static_cast<uint32_t>(prefix_len) - b_start);
        const BlockHandle h = sq.blocks[lb];
        PrefixIdentity pid = make_block_prefix_id_locked(seq_id, lb, n_valid);
        if (lb == 0) { prev_hash = hash_meta_base_locked(pid); }
        const uint64_t ch = hash_chain_step_locked(
            prev_hash, pid.pos_start,
            pid.token_ids.empty() ? nullptr : pid.token_ids.data(),
            static_cast<uint32_t>(pid.token_ids.size()));
        const PagedKvStatus st = seal_block_locked(h, pid, err_out, prev_h, ch, /*use_chained_hash=*/true);
        if (st != PagedKvStatus::Ok) { return st; }
        prev_hash = ch;
        prev_h = h;
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::fork_seq_prefix(
        int32_t       src_seq_id,
        int32_t       dst_seq_id,
        int32_t       prefix_len,
        int32_t &     out_reused_tokens,
        std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    out_reused_tokens = 0;
    if (!allocated_ ||
        src_seq_id < 0 || src_seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(src_seq_id)].active ||
        dst_seq_id < 0 || dst_seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(dst_seq_id)].active) {
        set_err(err_out, "invalid or inactive src/dst seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    if (src_seq_id == dst_seq_id) {
        set_err(err_out, "cannot fork sequence onto itself");
        return PagedKvStatus::InvalidArgument;
    }
    SeqState & src = seqs_[static_cast<size_t>(src_seq_id)];
    SeqState & dst = seqs_[static_cast<size_t>(dst_seq_id)];
    if (dst.n_used != 0) {
        set_err(err_out, "dst sequence must be empty before fork_seq_prefix");
        return PagedKvStatus::InvalidArgument;
    }
    if (prefix_len < -1) {
        set_err(err_out, "prefix_len must be >= -1");
        return PagedKvStatus::InvalidArgument;
    }
    const int32_t len = (prefix_len == -1) ? src.n_used : prefix_len;
    if (len < 0 || len > src.n_used) {
        set_err(err_out, "prefix_len out of source sequence bounds");
        return PagedKvStatus::InvalidArgument;
    }
    if (len == 0) { return PagedKvStatus::Ok; }
    if (src.swa_evicted_blocks > 0) {
        set_err(err_out, "cannot fork sequence across SWA-evicted window");
        return PagedKvStatus::InvalidArgument;
    }

    // Enforce isolation domain policy when both specify explicit non-empty domains.
    if (!src.isolation_domain.empty() && !dst.isolation_domain.empty() &&
        src.isolation_domain != dst.isolation_domain) {
        set_err(err_out, "isolation_domain mismatch between src and dst sequence");
        return PagedKvStatus::InvalidArgument;
    }
    if (!src.isolation_domain.empty() && dst.isolation_domain.empty()) {
        set_err(err_out, "dst sequence lacks matching isolation_domain for cross-sequence fork");
        return PagedKvStatus::InvalidArgument;
    }
    if (src.isolation_domain.empty() && !dst.isolation_domain.empty()) {
        set_err(err_out, "src sequence lacks matching isolation_domain for cross-sequence fork");
        return PagedKvStatus::InvalidArgument;
    }

    auto matches_non_domain = [](const PrefixIdentity & a, const PrefixIdentity & b) -> bool {
        return a.model_sha256   == b.model_sha256
            && a.tokenizer_sha256 == b.tokenizer_sha256
            && a.model_revision == b.model_revision
            && a.arch_kind      == b.arch_kind
            && a.rope_config    == b.rope_config
            && a.adapter_id     == b.adapter_id
            && a.exec_config    == b.exec_config
            && a.type_k         == b.type_k
            && a.type_v         == b.type_v
            && a.block_size     == b.block_size
            && a.pos_start      == b.pos_start
            && a.compat_digest   == b.compat_digest
            && a.geometry_digest == b.geometry_digest
            && a.token_ids       == b.token_ids;
    };

    const uint32_t n_blocks = (static_cast<uint32_t>(len) + cfg_.block_size - 1u) / cfg_.block_size;
    std::vector<PrefixIdentity> block_pids(n_blocks);
    std::vector<bool> keep_existing_seal(n_blocks, false);
    // Pre-validate all source blocks (ref_count overflow / migration / partial bounds / seal identity)
    // before mutating any block or dst sequence.
    for (uint32_t lb = 0; lb < n_blocks; ++lb) {
        const uint32_t b_start = lb * cfg_.block_size;
        const uint32_t n_valid = std::min<uint32_t>(cfg_.block_size, static_cast<uint32_t>(len) - b_start);
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(src.blocks[lb], st);
        if (!b) { return st; }
        if (b->state == BlockState::Migrating && b->mig_pending) {
            set_err(err_out, "source block has incomplete migration");
            return PagedKvStatus::TransferIncomplete;
        }
        if (b->ref_count == std::numeric_limits<uint32_t>::max()) {
            set_err(err_out, "ref_count overflow during fork");
            return PagedKvStatus::RefCountOverflow;
        }
        if (b->valid_tokens < n_valid || (n_valid < cfg_.block_size && b->valid_tokens != n_valid)) {
            set_err(err_out, "cannot fork strict sub-range inside a longer partial block");
            return PagedKvStatus::InvalidArgument;
        }
        PrefixIdentity pid = make_block_prefix_id_locked(src_seq_id, lb, n_valid);
        const BlockHandle prev_h = (lb == 0) ? BlockHandle{} : src.blocks[lb - 1];
        const uint32_t exp_prev_id  = prev_h.valid() ? prev_h.id : std::numeric_limits<uint32_t>::max();
        const uint32_t exp_prev_gen = prev_h.valid() ? prev_h.generation : 0u;
        if (b->sealed_prefix && b->has_prefix_key) {
            const bool parent_ok = (b->prev_block_id == exp_prev_id && b->prev_block_gen == exp_prev_gen);
            if (parent_ok && b->prefix_key == pid) {
                keep_existing_seal[lb] = true;
            } else if (parent_ok && src.isolation_domain.empty() && dst.isolation_domain.empty() &&
                       b->prefix_key.isolation_domain.rfind("__private_seq_", 0) == 0 &&
                       matches_non_domain(b->prefix_key, pid)) {
                // Allow nested/multi-generation explicit forks among private (empty-domain) sequences
                // while preserving the original private domain key (never publishing cross-tenant).
                keep_existing_seal[lb] = true;
            } else {
                set_err(err_out, "block already sealed with different prefix identity");
                return PagedKvStatus::InvalidArgument;
            }
        }
        block_pids[lb] = std::move(pid);
    }

    // Seal source blocks as immutable shared blocks and retain for dst (with full rollback on error).
    struct SealBackup {
        BlockHandle handle{};
        bool        was_sealed = false;
        BlockState  prev_state = BlockState::PrivateWritable;
        bool        prev_has_checksum = false;
        uint64_t    prev_checksum = 0;
        uint32_t    prev_parent_id = std::numeric_limits<uint32_t>::max();
        uint32_t    prev_parent_gen = 0;
    };
    std::vector<BlockHandle> shared_handles;
    std::vector<SealBackup>  seal_backups;
    shared_handles.reserve(n_blocks);
    seal_backups.reserve(n_blocks);
    uint64_t prev_hash = 0;
    BlockHandle prev_h{};
    for (uint32_t lb = 0; lb < n_blocks; ++lb) {
        const BlockHandle h = src.blocks[lb];
        if (lb == 0) {
            prev_hash = keep_existing_seal[lb]
                ? hash_meta_base_locked(blocks_[h.id].prefix_key)
                : hash_meta_base_locked(block_pids[lb]);
        }
        const uint64_t ch = keep_existing_seal[lb]
            ? blocks_[h.id].prefix_hash
            : hash_chain_step_locked(
                prev_hash, block_pids[lb].pos_start,
                block_pids[lb].token_ids.empty() ? nullptr : block_pids[lb].token_ids.data(),
                static_cast<uint32_t>(block_pids[lb].token_ids.size()));
        SealBackup bk{
            h, false, blocks_[h.id].state, blocks_[h.id].has_checksum, blocks_[h.id].checksum,
            blocks_[h.id].prev_block_id, blocks_[h.id].prev_block_gen};
        if (!keep_existing_seal[lb]) {
            const bool already_sealed = blocks_[h.id].sealed_prefix;
            PagedKvStatus st = seal_block_locked(h, block_pids[lb], err_out, prev_h, ch, /*use_chained_hash=*/true);
            if (st != PagedKvStatus::Ok) {
                for (size_t i = shared_handles.size(); i > 0; --i) {
                    const auto & rh = shared_handles[i - 1];
                    const auto & sb = seal_backups[i - 1];
                    if (blocks_[rh.id].ref_count > 0) { blocks_[rh.id].ref_count -= 1; }
                    if (!sb.was_sealed) {
                        unindex_prefix_locked(rh.id);
                        blocks_[rh.id].sealed_prefix = false;
                        blocks_[rh.id].state = sb.prev_state;
                        blocks_[rh.id].has_checksum = sb.prev_has_checksum;
                        blocks_[rh.id].checksum = sb.prev_checksum;
                        blocks_[rh.id].prev_block_id = sb.prev_parent_id;
                        blocks_[rh.id].prev_block_gen = sb.prev_parent_gen;
                    }
                }
                return st;
            }
            bk.was_sealed = already_sealed;
        } else {
            bk.was_sealed = true;
        }
        prev_hash = ch;
        prev_h = h;
        BlockEntry & b = blocks_[h.id];
        b.ref_count += 1;
        b.last_access_tick = ++tick_;
        shared_handles.push_back(h);
        seal_backups.push_back(bk);
    }

    dst.blocks = std::move(shared_handles);
    dst.token_ids.assign(src.token_ids.begin(), src.token_ids.begin() + len);
    dst.n_used = len;
    out_reused_tokens = len;
    counters_.prefix_hits += n_blocks;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::attach_cached_prefix(
        int32_t                      seq_id,
        const std::vector<int32_t> & tokens,
        int32_t &                    out_reused_tokens,
        std::string *                err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    out_reused_tokens = 0;
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    if (sq.n_used != 0) {
        set_err(err_out, "sequence must be empty before attach_cached_prefix");
        return PagedKvStatus::InvalidArgument;
    }
    if (!cfg_.enable_prefix_cache || tokens.empty() || sq.isolation_domain.empty()) {
        // Cross-request prefix reuse is disabled by default unless an explicit isolation_domain is set.
        if (!tokens.empty()) { counters_.prefix_misses += 1; }
        return PagedKvStatus::Ok;
    }

    const uint32_t max_blocks = (static_cast<uint32_t>(tokens.size()) + cfg_.block_size - 1u) / cfg_.block_size;
    std::vector<BlockHandle> matched;
    matched.reserve(max_blocks);
    int32_t matched_tokens = 0;

    // Z10B-02 (P4): O(B * bs) chained prefix lookup preserving compat_digest, isolation_domain,
    // and (prev_block_id, prev_block_gen) ABA lineage guard across all blocks.
    PrefixIdentity meta;
    meta.isolation_domain = sq.isolation_domain;
    meta.model_sha256     = cfg_.model_sha256;
    meta.tokenizer_sha256 = cfg_.tokenizer_sha256;
    meta.model_revision   = cfg_.model_revision;
    meta.arch_kind        = cfg_.arch_kind;
    meta.rope_config      = cfg_.rope_config;
    meta.adapter_id       = cfg_.adapter_id;
    meta.exec_config      = cfg_.exec_config;
    meta.type_k           = cfg_.type_k;
    meta.type_v           = cfg_.type_v;
    meta.block_size       = cfg_.block_size;
    meta.compat_digest    = cfg_.compat_digest;
    meta.geometry_digest  = geometry_digest_;
    uint64_t prev_hash = hash_meta_base_locked(meta);
    uint32_t prev_id   = std::numeric_limits<uint32_t>::max();
    uint32_t prev_gen  = 0u;

    for (uint32_t lb = 0; lb < max_blocks; ++lb) {
        const uint32_t b_start = lb * cfg_.block_size;
        const uint32_t n_valid = std::min<uint32_t>(cfg_.block_size, static_cast<uint32_t>(tokens.size()) - b_start);
        const int32_t * blk_toks = tokens.data() + b_start;
        const uint64_t hval = hash_chain_step_locked(prev_hash, static_cast<int32_t>(b_start), blk_toks, n_valid);
        auto it = prefix_index_.find(hval);
        if (it == prefix_index_.end()) {
            counters_.prefix_misses += 1;
            break;
        }
        uint32_t hit_id = std::numeric_limits<uint32_t>::max();
        for (uint32_t cand_id : it->second) {
            if (cand_id >= blocks_.size()) { continue; }
            const BlockEntry & cand = blocks_[cand_id];
            if (cand.state == BlockState::Free || !cand.sealed_prefix || !cand.has_prefix_key) { continue; }
            if (cand.state == BlockState::Migrating && cand.mig_pending) { continue; }
            if (cand.ref_count == std::numeric_limits<uint32_t>::max()) { continue; }
            const PrefixIdentity & pk = cand.prefix_key;
            const bool exact_match =
                cand.valid_tokens == n_valid &&
                cand.prev_block_id == prev_id &&
                cand.prev_block_gen == prev_gen &&
                pk.pos_start == static_cast<int32_t>(b_start) &&
                pk.isolation_domain == meta.isolation_domain &&
                pk.model_sha256 == meta.model_sha256 &&
                pk.tokenizer_sha256 == meta.tokenizer_sha256 &&
                pk.model_revision == meta.model_revision &&
                pk.arch_kind == meta.arch_kind &&
                pk.rope_config == meta.rope_config &&
                pk.adapter_id == meta.adapter_id &&
                pk.exec_config == meta.exec_config &&
                pk.type_k == meta.type_k &&
                pk.type_v == meta.type_v &&
                pk.block_size == meta.block_size &&
                pk.compat_digest == meta.compat_digest &&
                pk.geometry_digest == meta.geometry_digest &&
                pk.token_ids.size() == static_cast<size_t>(n_valid) &&
                std::memcmp(pk.token_ids.data(), blk_toks, static_cast<size_t>(n_valid) * sizeof(int32_t)) == 0;
            if (exact_match) {
                hit_id = cand_id;
                break;
            }
            counters_.hash_collisions += 1;
        }
        if (hit_id == std::numeric_limits<uint32_t>::max()) {
            counters_.prefix_misses += 1;
            break;
        }
        BlockEntry & hit = blocks_[hit_id];
        if (cfg_.enable_checksums && fault_.corrupt_block_id == static_cast<int32_t>(hit_id)) {
            set_err(err_out, "corrupted cached block checksum detected");
            for (const auto & mh : matched) { release_block_locked(mh, nullptr); }
            return PagedKvStatus::IntegrityMismatch;
        }
        if (cfg_.enable_checksums && hit.has_checksum) {
            const uint64_t actual = compute_checksum_locked(hit);
            if (actual != hit.checksum) {
                for (const auto & mh : matched) { release_block_locked(mh, nullptr); }
                set_err(err_out, "cached block checksum mismatch");
                return PagedKvStatus::IntegrityMismatch;
            }
        }
        hit.ref_count += 1;
        hit.last_access_tick = ++tick_;
        matched.push_back(BlockHandle{ hit_id, hit.generation });
        matched_tokens += static_cast<int32_t>(n_valid);
        prev_hash = hval;
        prev_id   = hit_id;
        prev_gen  = hit.generation;
        counters_.prefix_hits += 1;
    }

    if (!matched.empty()) {
        sq.blocks = std::move(matched);
        sq.token_ids.assign(tokens.begin(), tokens.begin() + matched_tokens);
        sq.n_used = matched_tokens;
        out_reused_tokens = matched_tokens;
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::evict_or_demote_for_tier_locked(KvTier target_tier, std::string * err_out) {
    if (reclaim_unused_locked(target_tier, 1) > 0) {
        counters_.evictions += 1;
        return PagedKvStatus::Ok;
    }
    if (target_tier == KvTier::Gpu && host_slab_.total_blocks > 0) {
        // Choose oldest unpinned, non-migrating block on GPU (prefer SharedImmutable with ref_count <= 1).
        uint32_t best_id = std::numeric_limits<uint32_t>::max();
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        int best_pri = 99;
        for (uint32_t id = 0; id < static_cast<uint32_t>(blocks_.size()); ++id) {
            const BlockEntry & b = blocks_[id];
            if (b.tier != KvTier::Gpu || b.state == BlockState::Free || b.exec_pins > 0 || b.mig_pending) {
                continue;
            }
            const int pri = (b.state == BlockState::SharedImmutable && b.ref_count == 0) ? 0 :
                            (b.state == BlockState::SharedImmutable ? 1 : 2);
            if (pri < best_pri || (pri == best_pri && b.last_access_tick < best_tick)) {
                best_pri = pri;
                best_tick = b.last_access_tick;
                best_id = id;
            }
        }
        if (best_id != std::numeric_limits<uint32_t>::max()) {
            const BlockHandle vh{ best_id, blocks_[best_id].generation };
            const PagedKvStatus st = migrate_block_locked(vh, KvTier::Host, /*async=*/false, err_out);
            if (st == PagedKvStatus::Ok) {
                counters_.evictions += 1;
                return PagedKvStatus::Ok;
            }
            return st;
        }
    }
    set_err(err_out, "no evictable or demotable KV blocks available");
    return PagedKvStatus::OutOfMemory;
}

PagedKvStatus PagedKvCache::ensure_writable_locked(
        int32_t       seq_id,
        uint32_t      logical_blk,
        BlockHandle & out_h,
        std::string * err_out) {
    out_h = {};
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    if (logical_blk >= sq.blocks.size()) {
        set_err(err_out, "logical_blk out of sequence block table bounds");
        return PagedKvStatus::InvalidArgument;
    }
    const BlockHandle old_h = sq.blocks[logical_blk];
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * old_b = lookup_block_locked(old_h, st);
    if (!old_b) { return st; }
    if (old_b->state == BlockState::Migrating && old_b->mig_pending) {
        set_err(err_out, "cannot COW block while migration is incomplete");
        return PagedKvStatus::TransferIncomplete;
    }
    if (old_b->state == BlockState::PrivateWritable && old_b->ref_count == 1) {
        out_h = old_h;
        return PagedKvStatus::Ok;
    }

    // Copy-on-write: allocate fresh PrivateWritable block in the same tier (preserve dtype/residency).
    const KvTier tier = old_b->tier;
    const uint32_t src_slot = old_b->slot_index;
    const uint32_t n_valid = old_b->valid_tokens;
    BlockHandle new_h{};
    st = allocate_block_locked(tier, new_h, err_out);
    if (st == PagedKvStatus::OutOfMemory && !(tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
        if (evict_or_demote_for_tier_locked(tier, nullptr) == PagedKvStatus::Ok) {
            st = allocate_block_locked(tier, new_h, err_out);
        }
    }
    if (st != PagedKvStatus::Ok) {
        counters_.cow_failures += 1;
        return st;
    }
    BlockEntry & new_b = blocks_[new_h.id];
    std::string cerr;
    st = copy_all_layers_locked(tier, src_slot, tier, new_b.slot_index, n_valid, /*async=*/false, nullptr, &cerr);
    if (st != PagedKvStatus::Ok) {
        counters_.cow_failures += 1;
        release_block_locked(new_h, nullptr);
        set_err(err_out, "COW copy failed: " + cerr);
        return st;
    }
    if (aux_mirror_.copy_slots && n_valid > 0 &&
        !mirror_aux_slots_locked(tier, src_slot, new_b.slot_index, n_valid, &cerr)) {
        counters_.cow_failures += 1;
        release_block_locked(new_h, nullptr);
        set_err(err_out, "auxiliary COW slot copy failed: " + cerr);
        return PagedKvStatus::InternalError;
    }
    new_b.valid_tokens = n_valid;
    new_b.last_access_tick = ++tick_;
    if (cfg_.enable_checksums) {
        new_b.checksum = compute_checksum_locked(new_b);
        new_b.has_checksum = true;
    }

    sq.blocks[logical_blk] = new_h;
    release_block_locked(old_h, nullptr);
    counters_.cow_copies += 1;
    counters_.cow_bytes += static_cast<uint64_t>(n_valid) * row_bytes_all_layers_;
    out_h = new_h;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::ensure_writable_block(
        int32_t       seq_id,
        uint32_t      logical_blk,
        BlockHandle & out_h,
        std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return ensure_writable_locked(seq_id, logical_blk, out_h, err_out);
}

} // namespace zwaan::native
