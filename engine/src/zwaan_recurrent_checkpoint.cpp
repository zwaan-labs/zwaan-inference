// Zwaan Native Hybrid Recurrent State — Snapshots, Checkpoints, Fork & Tier Migration (Z4.2 / #27).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_checked_math.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_recurrent_state.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace zwaan::native {

namespace {

inline bool set_err(std::string * err_out, const std::string & msg) {
    if (err_out) { *err_out = msg; }
    return false;
}

inline bool d2d_backup_env_enabled_ckpt() {
    return zwaan_effective_policy().recr_d2d_backup_disable == 0u;
}

inline void reset_tx_keep_cap(RecurrentTxHandle & tx) {
    tx.valid            = false;
    tx.on_gpu_shadow    = false;
    tx.has_host_payload = false;
    tx.seq_id           = -1;
    tx.seq_gen          = 0;
    tx.tier_epoch       = 0;
    tx.prefix_len       = 0;
    tx.token_ids_len    = 0;
    tx.origin_store     = nullptr;
    tx.isolation_domain.clear();
}

} // namespace

RecurrentStatus RecurrentStateStore::begin_seq_tx(
        int32_t             seq_id,
        RecurrentTxHandle & tx,
        std::string *       err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "inactive or invalid seq_id");
        return RecurrentStatus::InactiveSequence;
    }
    const size_t su = static_cast<size_t>(seq_id);
    if (tx.valid || tx_active_gen_[su] != 0u) {
        set_err(err_out, "active recurrent transaction already open on handle or seq_id");
        return RecurrentStatus::InvalidArgument;
    }
    reset_tx_keep_cap(tx);
    const auto & sq = seqs_[su];
    if (active_tier_ == KvTier::Gpu && d2d_backup_active_ && gpu_backend_) {
        if (!copy_seq_shadow_locked(seq_id, /*save_to_shadow=*/true, err_out, /*sync_ops=*/false)) {
            return RecurrentStatus::InternalError;
        }
        tx.on_gpu_shadow = true;
        tx_owns_gpu_shadow_[su] = 1u;
    } else {
        if (!read_seq_bytes_locked(seq_id, tx.conv_scratch, tx.ssm_scratch, tx.ple_scratch, err_out)) {
            return RecurrentStatus::InternalError;
        }
        tx.has_host_payload = true;
    }
    tx.seq_id        = seq_id;
    tx.seq_gen       = sq.gen;
    tx.tier_epoch    = tier_epoch_;
    tx.prefix_len    = sq.n_used;
    tx.token_ids_len = sq.token_ids.size();
    tx.origin_store  = this;
    if (sq.isolation_domain.empty()) {
        char dom_buf[64];
        const int n = std::snprintf(dom_buf, sizeof(dom_buf), "__private_seq_%d_g%u", seq_id, sq.gen);
        tx.isolation_domain.assign(dom_buf, n > 0 ? static_cast<size_t>(n) : 0u);
    } else {
        tx.isolation_domain = sq.isolation_domain;
    }
    tx_active_gen_[su]   = sq.gen;
    tx_active_epoch_[su] = tier_epoch_;
    tx.valid             = true;
    counters_.tx_backups += 1;
    return RecurrentStatus::Ok;
}

void RecurrentStateStore::commit_seq_tx(RecurrentTxHandle & tx) {
    std::lock_guard<std::mutex> lk(mu_);
    if (tx.valid && allocated_ && tx.origin_store == this && tx.seq_id >= 0 && tx.seq_id < cfg_.n_seq_max) {
        const size_t su = static_cast<size_t>(tx.seq_id);
        if (tx_active_gen_[su] == tx.seq_gen && tx_active_epoch_[su] == tx.tier_epoch) {
            tx_owns_gpu_shadow_[su] = 0u;
            tx_active_gen_[su]      = 0u;
            tx_active_epoch_[su]    = 0u;
        }
    }
    reset_tx_keep_cap(tx);
}

RecurrentStatus RecurrentStateStore::rollback_seq_tx(RecurrentTxHandle & tx, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    const bool    was_valid    = tx.valid;
    const bool    on_gpu       = tx.on_gpu_shadow;
    const bool    has_host     = tx.has_host_payload;
    const int32_t seq_id       = tx.seq_id;
    const uint32_t seq_gen     = tx.seq_gen;
    const uint64_t epoch       = tx.tier_epoch;
    const int32_t prefix_len   = tx.prefix_len;
    const size_t  tok_len      = tx.token_ids_len;
    const void *  origin       = tx.origin_store;

    auto release_owner = [&]() {
        if (origin == this && allocated_ && seq_id >= 0 && seq_id < cfg_.n_seq_max) {
            const size_t su = static_cast<size_t>(seq_id);
            if (tx_active_gen_[su] == seq_gen && tx_active_epoch_[su] == epoch) {
                tx_owns_gpu_shadow_[su] = 0u;
                tx_active_gen_[su]      = 0u;
                tx_active_epoch_[su]    = 0u;
            }
        }
    };

    if (!was_valid) {
        reset_tx_keep_cap(tx);
        set_err(err_out, "cannot roll back invalid recurrent transaction");
        return RecurrentStatus::InvalidArgument;
    }
    if (!allocated_ || origin != this || seq_id < 0 || seq_id >= cfg_.n_seq_max ||
        !seqs_[static_cast<size_t>(seq_id)].active) {
        release_owner();
        reset_tx_keep_cap(tx);
        set_err(err_out, "inactive sequence or foreign store during recurrent transaction rollback");
        return RecurrentStatus::IncompatibleState;
    }
    const size_t su = static_cast<size_t>(seq_id);
    if (epoch != tier_epoch_) {
        release_owner();
        reset_tx_keep_cap(tx);
        set_err(err_out, "recurrent tier migrated during active transaction; tx invalidated");
        return RecurrentStatus::IncompatibleState;
    }
    auto & sq = seqs_[su];
    if (sq.gen != seq_gen) {
        release_owner();
        reset_tx_keep_cap(tx);
        set_err(err_out, "sequence generation mismatch during active transaction; tx invalidated");
        return RecurrentStatus::IncompatibleState;
    }
    const bool dom_match = sq.isolation_domain.empty()
        ? (tx.isolation_domain == default_domain_locked(seq_id, sq.gen))
        : (tx.isolation_domain == sq.isolation_domain);
    if (!dom_match) {
        release_owner();
        reset_tx_keep_cap(tx);
        set_err(err_out, "isolation domain mismatch during active transaction; tx invalidated");
        return RecurrentStatus::IncompatibleState;
    }
    if (prefix_len < 0 || tok_len > sq.token_ids.size()) {
        release_owner();
        reset_tx_keep_cap(tx);
        set_err(err_out, "recurrent transaction metadata mismatch during rollback");
        return RecurrentStatus::IntegrityMismatch;
    }
    if (on_gpu) {
        if (active_tier_ != KvTier::Gpu || !d2d_backup_active_ || !gpu_backend_ || tx_owns_gpu_shadow_[su] == 0u) {
            release_owner();
            reset_tx_keep_cap(tx);
            set_err(err_out, "GPU shadow backup unavailable during transaction rollback; tx invalidated");
            return RecurrentStatus::IncompatibleState;
        }
        if (!copy_seq_shadow_locked(seq_id, /*save_to_shadow=*/false, err_out, /*sync_ops=*/false)) {
            release_owner();
            reset_tx_keep_cap(tx);
            return RecurrentStatus::InternalError;
        }
    } else if (has_host) {
        if (!write_seq_bytes_locked(seq_id, tx.conv_scratch, tx.ssm_scratch, tx.ple_scratch, err_out)) {
            release_owner();
            reset_tx_keep_cap(tx);
            return RecurrentStatus::InternalError;
        }
    } else {
        release_owner();
        reset_tx_keep_cap(tx);
        set_err(err_out, "recurrent transaction has no backing payload");
        return RecurrentStatus::InternalError;
    }
    sq.n_used = prefix_len;
    if (sq.token_ids.size() > tok_len) {
        sq.token_ids.resize(tok_len);
    }
    release_owner();
    reset_tx_keep_cap(tx);
    counters_.tx_rollbacks += 1;
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::save_seq_snapshot(
        int32_t                  seq_id,
        RecurrentStateSnapshot & out_snap,
        std::string *            err_out) const {
    std::lock_guard<std::mutex> lk(mu_);
    out_snap = RecurrentStateSnapshot{};
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "inactive or invalid seq_id"); return RecurrentStatus::InactiveSequence;
    }
    const auto & sq = seqs_[static_cast<size_t>(seq_id)];
    if (!read_seq_bytes_locked(seq_id, out_snap.conv_bytes, out_snap.ssm_bytes, out_snap.ple_bytes, err_out)) {
        return RecurrentStatus::InternalError;
    }
    out_snap.prefix_len = sq.n_used;
    out_snap.seq_gen = sq.gen;
    out_snap.owner_seq_id = seq_id;
    out_snap.origin_store = this;
    out_snap.isolation_domain = sq.isolation_domain.empty() ? default_domain_locked(seq_id, sq.gen) : sq.isolation_domain;
    out_snap.token_ids = sq.token_ids;
    out_snap.compat = cfg_.compat;
    out_snap.compat.isolation_domain = out_snap.isolation_domain;
    out_snap.checksum = hash_seq_payload_locked(out_snap.conv_bytes, out_snap.ssm_bytes, out_snap.ple_bytes);
    out_snap.valid = true;
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::restore_seq_snapshot(
        int32_t                        seq_id,
        const RecurrentStateSnapshot & snap,
        const StateCompatDescriptor &  current_compat,
        StateTransitionKind            transition,
        bool                           physical_move_checksum_verified,
        std::string *                  err_out,
        bool                           allow_unverified_same_seq_live) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "inactive or invalid seq_id"); return RecurrentStatus::InactiveSequence;
    }
    if (!snap.valid) {
        set_err(err_out, "cannot restore invalid recurrent snapshot");
        return RecurrentStatus::InvalidArgument;
    }
    const auto & cur_sq = seqs_[static_cast<size_t>(seq_id)];
    if (allow_unverified_same_seq_live &&
        (transition != StateTransitionKind::ReuseInPlace ||
         snap.origin_store != this ||
         snap.owner_seq_id != seq_id ||
         snap.seq_gen != cur_sq.gen ||
         snap.compat.isolation_domain != snap.isolation_domain)) {
        set_err(err_out, "unverified live snapshot rollback denied (store, seq_id, generation, domain, or transition mismatch)");
        return RecurrentStatus::IncompatibleState;
    }
    StateCompatDescriptor cur = current_compat;
    if (cur.isolation_domain.empty()) {
        cur.isolation_domain = cur_sq.isolation_domain.empty() ? default_domain_locked(seq_id, cur_sq.gen) : cur_sq.isolation_domain;
    }
    const StateCompatResult cr = evaluate_state_compatibility(
        snap.compat, cur, transition, physical_move_checksum_verified, allow_unverified_same_seq_live);
    if (!cr.compatible()) {
        set_err(err_out, cr.reason);
        return RecurrentStatus::IncompatibleState;
    }
    const uint64_t actual = hash_seq_payload_locked(snap.conv_bytes, snap.ssm_bytes, snap.ple_bytes);
    if (actual != snap.checksum) {
        set_err(err_out, "recurrent snapshot checksum mismatch; live state untouched");
        return RecurrentStatus::IntegrityMismatch;
    }
    if (!write_seq_bytes_locked(seq_id, snap.conv_bytes, snap.ssm_bytes, snap.ple_bytes, err_out)) {
        return RecurrentStatus::InternalError;
    }
    auto & sq = seqs_[static_cast<size_t>(seq_id)];
    sq.n_used = snap.prefix_len;
    sq.token_ids = snap.token_ids;
    return RecurrentStatus::Ok;
}

void RecurrentStateStore::evict_checkpoints_locked() {
    while (!checkpoints_.empty() &&
           ((cfg_.max_checkpoints > 0 && checkpoints_.size() > cfg_.max_checkpoints) ||
            (cfg_.max_checkpoint_bytes > 0 && checkpoint_bytes_ > cfg_.max_checkpoint_bytes))) {
        const auto & old = checkpoints_.back();
        const uint64_t b = old.conv_bytes.size() + old.ssm_bytes.size() + old.ple_bytes.size();
        checkpoint_bytes_ = (checkpoint_bytes_ >= b) ? (checkpoint_bytes_ - b) : 0;
        checkpoints_.pop_back();
    }
}

RecurrentStatus RecurrentStateStore::seal_prefix_checkpoint(int32_t seq_id, int32_t prefix_len, std::string * err_out) {
    RecurrentStateSnapshot snap;
    const RecurrentStatus st = save_seq_snapshot(seq_id, snap, err_out);
    if (st != RecurrentStatus::Ok) { return st; }
    if (prefix_len > 0 && prefix_len != snap.prefix_len) {
        set_err(err_out, "recurrent checkpoint can only be sealed at the sequence's exact current boundary (" +
                         std::to_string(snap.prefix_len) + "), got " + std::to_string(prefix_len));
        return RecurrentStatus::NoCheckpoint;
    }
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t b = snap.conv_bytes.size() + snap.ssm_bytes.size() + snap.ple_bytes.size();
    if (cfg_.max_checkpoint_bytes > 0 && b > cfg_.max_checkpoint_bytes) {
        set_err(err_out, "recurrent snapshot exceeds max_checkpoint_bytes");
        return RecurrentStatus::OutOfMemory;
    }
    // Replace exact duplicate if present.
    for (auto it = checkpoints_.begin(); it != checkpoints_.end(); ) {
        if (it->prefix_len == snap.prefix_len &&
            it->isolation_domain == snap.isolation_domain &&
            it->token_ids == snap.token_ids &&
            evaluate_state_compatibility(it->compat, snap.compat, StateTransitionKind::ReuseInPlace).compatible()) {
            const uint64_t ob = it->conv_bytes.size() + it->ssm_bytes.size() + it->ple_bytes.size();
            checkpoint_bytes_ = (checkpoint_bytes_ >= ob) ? (checkpoint_bytes_ - ob) : 0;
            it = checkpoints_.erase(it);
        } else {
            ++it;
        }
    }
    checkpoints_.push_front(std::move(snap));
    checkpoint_bytes_ += b;
    evict_checkpoints_locked();
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::find_and_restore_prefix_checkpoint(
        int32_t                       seq_id,
        const std::vector<int32_t> &  tokens,
        const StateCompatDescriptor & current_compat,
        int32_t &                     out_reused_tokens,
        std::string *                 err_out) {
    out_reused_tokens = 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "inactive or invalid seq_id"); return RecurrentStatus::InactiveSequence;
    }
    if (seqs_[static_cast<size_t>(seq_id)].n_used != 0) {
        set_err(err_out, "prefix checkpoint restore requires empty destination sequence");
        return RecurrentStatus::InvalidArgument;
    }
    const auto & sq = seqs_[static_cast<size_t>(seq_id)];
    StateCompatDescriptor cur = current_compat;
    cur.isolation_domain = sq.isolation_domain.empty() ? default_domain_locked(seq_id, sq.gen) : sq.isolation_domain;

    // Pick longest exact-matching compatible checkpoint strictly inside `tokens`.
    auto best = checkpoints_.end();
    for (auto it = checkpoints_.begin(); it != checkpoints_.end(); ++it) {
        if (it->prefix_len <= 0 || static_cast<size_t>(it->prefix_len) > tokens.size()) { continue; }
        if (it->isolation_domain != cur.isolation_domain) { continue; }
        if (!evaluate_state_compatibility(it->compat, cur, StateTransitionKind::ReuseInPlace).compatible()) { continue; }
        if (it->token_ids.size() != static_cast<size_t>(it->prefix_len)) { continue; }
        if (!std::equal(it->token_ids.begin(), it->token_ids.end(), tokens.begin())) { continue; }
        if (best == checkpoints_.end() || it->prefix_len > best->prefix_len) {
            best = it;
        }
    }
    if (best == checkpoints_.end()) {
        counters_.checkpoint_misses += 1;
        return RecurrentStatus::NoCheckpoint;
    }
    const uint64_t actual = hash_seq_payload_locked(best->conv_bytes, best->ssm_bytes, best->ple_bytes);
    if (actual != best->checksum) {
        set_err(err_out, "cached recurrent checkpoint checksum mismatch");
        return RecurrentStatus::IntegrityMismatch;
    }
    if (!write_seq_bytes_locked(seq_id, best->conv_bytes, best->ssm_bytes, best->ple_bytes, err_out)) {
        return RecurrentStatus::InternalError;
    }
    seqs_[static_cast<size_t>(seq_id)].n_used = best->prefix_len;
    seqs_[static_cast<size_t>(seq_id)].token_ids = best->token_ids;
    out_reused_tokens = best->prefix_len;
    counters_.checkpoint_hits += 1;
    // Promote to MRU.
    checkpoints_.splice(checkpoints_.begin(), checkpoints_, best);
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::rollback_seq_to_checkpoint(
        int32_t                       seq_id,
        int32_t                       target_len,
        const StateCompatDescriptor & current_compat,
        std::string *                 err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "inactive or invalid seq_id"); return RecurrentStatus::InactiveSequence;
    }
    auto & sq = seqs_[static_cast<size_t>(seq_id)];
    if (target_len == sq.n_used) { return RecurrentStatus::Ok; }
    if (target_len == 0) {
        if (!zero_seq_slot_locked(seq_id, err_out)) { return RecurrentStatus::InternalError; }
        sq.n_used = 0;
        sq.token_ids.clear();
        return RecurrentStatus::Ok;
    }
    if (target_len < 0 || target_len > sq.n_used) {
        set_err(err_out, "invalid recurrent rollback target_len");
        return RecurrentStatus::InvalidArgument;
    }
    StateCompatDescriptor cur = current_compat;
    cur.isolation_domain = sq.isolation_domain.empty() ? default_domain_locked(seq_id, sq.gen) : sq.isolation_domain;
    for (auto it = checkpoints_.begin(); it != checkpoints_.end(); ++it) {
        if (it->prefix_len != target_len) { continue; }
        if (it->isolation_domain != cur.isolation_domain) { continue; }
        if (!evaluate_state_compatibility(it->compat, cur, StateTransitionKind::ReuseInPlace).compatible()) { continue; }
        if (it->token_ids.size() != static_cast<size_t>(target_len) || sq.token_ids.size() < it->token_ids.size()) { continue; }
        if (!std::equal(it->token_ids.begin(), it->token_ids.end(), sq.token_ids.begin())) { continue; }
        const uint64_t actual = hash_seq_payload_locked(it->conv_bytes, it->ssm_bytes, it->ple_bytes);
        if (actual != it->checksum) {
            set_err(err_out, "recurrent checkpoint checksum mismatch during rollback");
            return RecurrentStatus::IntegrityMismatch;
        }
        if (!write_seq_bytes_locked(seq_id, it->conv_bytes, it->ssm_bytes, it->ple_bytes, err_out)) {
            return RecurrentStatus::InternalError;
        }
        sq.n_used = target_len;
        sq.token_ids.resize(static_cast<size_t>(target_len));
        counters_.tx_rollbacks += 1;
        return RecurrentStatus::Ok;
    }
    set_err(err_out, "no exact recurrent state checkpoint exists at pos=" + std::to_string(target_len));
    return RecurrentStatus::NoCheckpoint;
}

void RecurrentStateStore::clear_checkpoints() {
    std::lock_guard<std::mutex> lk(mu_);
    checkpoints_.clear();
    checkpoint_bytes_ = 0;
}

RecurrentStatus RecurrentStateStore::fork_seq_state(
        int32_t       src_seq_id,
        int32_t       dst_seq_id,
        int32_t       expected_prefix_len,
        std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ ||
        src_seq_id < 0 || src_seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(src_seq_id)].active ||
        dst_seq_id < 0 || dst_seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(dst_seq_id)].active) {
        set_err(err_out, "inactive or invalid src/dst seq_id for recurrent fork");
        return RecurrentStatus::InactiveSequence;
    }
    if (src_seq_id == dst_seq_id) {
        set_err(err_out, "cannot fork sequence onto itself");
        return RecurrentStatus::InvalidArgument;
    }
    auto & src = seqs_[static_cast<size_t>(src_seq_id)];
    auto & dst = seqs_[static_cast<size_t>(dst_seq_id)];
    if (dst.n_used != 0) {
        set_err(err_out, "destination sequence must be empty before recurrent fork");
        return RecurrentStatus::InvalidArgument;
    }
    if (tx_active_gen_[static_cast<size_t>(dst_seq_id)] != 0u) {
        set_err(err_out, "cannot fork into sequence with active recurrent transaction");
        return RecurrentStatus::InvalidArgument;
    }
    if (!src.isolation_domain.empty() && !dst.isolation_domain.empty() &&
        src.isolation_domain != dst.isolation_domain) {
        set_err(err_out, "cross-domain recurrent state fork denied");
        return RecurrentStatus::IncompatibleState;
    }
    if (src.isolation_domain.empty() != dst.isolation_domain.empty()) {
        set_err(err_out, "cross-domain recurrent state fork denied (one sequence lacks explicit isolation_domain)");
        return RecurrentStatus::IncompatibleState;
    }
    if (expected_prefix_len != src.n_used) {
        set_err(err_out, "recurrent fork requires exact full prefix match (src=" +
                         std::to_string(src.n_used) + ", req=" + std::to_string(expected_prefix_len) + ")");
        return RecurrentStatus::NoCheckpoint;
    }
    std::vector<uint8_t> cb, sb, pb;
    if (!read_seq_bytes_locked(src_seq_id, cb, sb, pb, err_out)) {
        return RecurrentStatus::InternalError;
    }
    if (!write_seq_bytes_locked(dst_seq_id, cb, sb, pb, err_out)) {
        return RecurrentStatus::InternalError;
    }
    dst.n_used = src.n_used;
    dst.token_ids = src.token_ids;
    counters_.fork_copies += 1;
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::compute_seq_checksum(
        int32_t       seq_id,
        uint64_t &    out_checksum,
        std::string * err_out) const {
    std::lock_guard<std::mutex> lk(mu_);
    out_checksum = 0;
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "inactive or invalid seq_id"); return RecurrentStatus::InactiveSequence;
    }
    std::vector<uint8_t> cb, sb, pb;
    if (!read_seq_bytes_locked(seq_id, cb, sb, pb, err_out)) {
        return RecurrentStatus::InternalError;
    }
    out_checksum = hash_seq_payload_locked(cb, sb, pb);
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::verify_seq_integrity(
        int32_t       seq_id,
        uint64_t      expected_checksum,
        std::string * err_out) const {
    uint64_t actual = 0;
    const RecurrentStatus st = compute_seq_checksum(seq_id, actual, err_out);
    if (st != RecurrentStatus::Ok) { return st; }
    if (actual != expected_checksum) {
        set_err(err_out, "recurrent state integrity checksum mismatch");
        return RecurrentStatus::IntegrityMismatch;
    }
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::validate_qsa_remaps_locked(
        const std::vector<QsaSlotRemap> & remaps,
        uint32_t                          block_size,
        std::string *                     err_out) const {
    if (!allocated_) {
        set_err(err_out, "recurrent store not allocated for QSA k-pool remap");
        return RecurrentStatus::InternalError;
    }
    if (remaps.empty()) { return RecurrentStatus::Ok; }
    if (block_size == 0) {
        set_err(err_out, "QSA k-pool remap requires block_size > 0");
        return RecurrentStatus::InvalidArgument;
    }
    std::unordered_set<uint32_t> dst_seen;
    for (const auto & rm : remaps) {
        if (rm.n_rows == 0) { continue; }
        if (rm.n_rows > block_size) {
            set_err(err_out, "QSA k-pool remap n_rows exceeds block_size");
            return RecurrentStatus::InvalidArgument;
        }
        if (!dst_seen.insert(rm.dst_slot).second) {
            set_err(err_out, "QSA k-pool remap contains duplicate dst_slot");
            return RecurrentStatus::InvalidArgument;
        }
        const uint64_t src_r = static_cast<uint64_t>(rm.src_slot) * block_size;
        const uint64_t dst_r = static_cast<uint64_t>(rm.dst_slot) * block_size;
        if (src_r > std::numeric_limits<uint32_t>::max() || dst_r > std::numeric_limits<uint32_t>::max()) {
            set_err(err_out, "QSA k-pool remap row index overflow");
            return RecurrentStatus::IntegerOverflow;
        }
        const uint64_t src_end = src_r + rm.n_rows;
        const uint64_t dst_end = dst_r + rm.n_rows;
        for (const auto & lb : layers_) {
            if (!lb.qsa_kpool) { continue; }
            const uint64_t cap = lb.qsa_kpool->ne[1] > 0 ? static_cast<uint64_t>(lb.qsa_kpool->ne[1]) : 0u;
            if (src_end > cap || dst_end > cap) {
                set_err(err_out, "QSA k-pool remap slot range out of bounds");
                return RecurrentStatus::InvalidArgument;
            }
        }
    }
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::copy_qsa_kpool_slots(
        KvTier        expected_tier,
        uint32_t      src_slot,
        uint32_t      dst_slot,
        uint32_t      block_size,
        uint32_t      n_rows,
        std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) {
        set_err(err_out, "recurrent store not allocated for QSA k-pool slot copy");
        return RecurrentStatus::InternalError;
    }
    if (expected_tier != active_tier_) {
        set_err(err_out, "QSA k-pool tier mismatch during slot copy");
        return RecurrentStatus::IncompatibleState;
    }
    if (n_rows == 0 || src_slot == dst_slot) { return RecurrentStatus::Ok; }
    if (block_size == 0 || n_rows > block_size) {
        set_err(err_out, "invalid block_size or n_rows in QSA k-pool slot copy");
        return RecurrentStatus::InvalidArgument;
    }
    const uint64_t src_r = static_cast<uint64_t>(src_slot) * block_size;
    const uint64_t dst_r = static_cast<uint64_t>(dst_slot) * block_size;
    if (src_r > std::numeric_limits<uint32_t>::max() || dst_r > std::numeric_limits<uint32_t>::max()) {
        set_err(err_out, "QSA k-pool slot copy row index overflow");
        return RecurrentStatus::IntegerOverflow;
    }
    return copy_qsa_kpool_rows_locked(
        static_cast<uint32_t>(src_r), static_cast<uint32_t>(dst_r), n_rows, err_out);
}

RecurrentStatus RecurrentStateStore::remap_qsa_kpool_slots(
        const std::vector<QsaSlotRemap> & remaps,
        uint32_t                          block_size,
        std::string *                     err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    const RecurrentStatus vst = validate_qsa_remaps_locked(remaps, block_size, err_out);
    if (vst != RecurrentStatus::Ok || remaps.empty()) { return vst; }
    sync_gpu_locked();
    for (const auto & lb : layers_) {
        if (!lb.qsa_kpool) { continue; }
        const size_t row_bytes = lb.qsa_kpool->nb[1];
        std::vector<std::vector<uint8_t>> staged;
        staged.reserve(remaps.size());
        for (const auto & rm : remaps) {
            if (rm.n_rows == 0 || rm.src_slot == rm.dst_slot) {
                staged.emplace_back();
                continue;
            }
            const size_t src_off = static_cast<size_t>(rm.src_slot) * static_cast<size_t>(block_size) * row_bytes;
            const size_t nbytes  = static_cast<size_t>(rm.n_rows) * row_bytes;
            std::vector<uint8_t> buf(nbytes);
            if (active_tier_ == KvTier::Host && lb.qsa_kpool->data) {
                std::memcpy(buf.data(), static_cast<const uint8_t *>(lb.qsa_kpool->data) + src_off, nbytes);
            } else {
                ggml_backend_tensor_get(lb.qsa_kpool, buf.data(), src_off, nbytes);
            }
            staged.push_back(std::move(buf));
        }
        for (size_t k = 0; k < remaps.size(); ++k) {
            if (staged[k].empty()) { continue; }
            const auto & rm = remaps[k];
            const size_t dst_off = static_cast<size_t>(rm.dst_slot) * static_cast<size_t>(block_size) * row_bytes;
            if (active_tier_ == KvTier::Host && lb.qsa_kpool->data) {
                std::memcpy(static_cast<uint8_t *>(lb.qsa_kpool->data) + dst_off, staged[k].data(), staged[k].size());
            } else {
                ggml_backend_tensor_set(lb.qsa_kpool, staged[k].data(), dst_off, staged[k].size());
            }
        }
    }
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::migrate_all_tier(
        KvTier                            dst_tier,
        bool                              verify_checksum,
        std::string *                     err_out,
        const std::vector<QsaSlotRemap> * qsa_remap,
        uint32_t                          qsa_block_size) {
    const bool has_remap = (qsa_remap != nullptr && !qsa_remap->empty());
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!allocated_) { set_err(err_out, "recurrent store not allocated"); return RecurrentStatus::InternalError; }
        if (has_remap) {
            const RecurrentStatus vst = validate_qsa_remaps_locked(*qsa_remap, qsa_block_size, err_out);
            if (vst != RecurrentStatus::Ok) {
                counters_.mig_failures += 1;
                return vst;
            }
        }
        if (dst_tier == active_tier_ && !has_remap) { return RecurrentStatus::Ok; }
    }
    if (dst_tier == active_tier_ && has_remap) {
        return remap_qsa_kpool_slots(*qsa_remap, qsa_block_size, err_out);
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (dst_tier == active_tier_) { return RecurrentStatus::Ok; }
    if (dst_tier == KvTier::Gpu && !gpu_dev_) {
        set_err(err_out, "GPU tier unavailable for recurrent state migration");
        return RecurrentStatus::Unsupported;
    }

    // Snapshot all active sequences (+ QSA k-pool cache bytes if present) before swapping slabs.
    struct SavedRow { int32_t s; std::vector<uint8_t> c, m, p; uint64_t csum; };
    std::vector<SavedRow> rows;
    rows.reserve(seqs_.size());
    uint64_t moved_bytes = 0;
    for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
        if (!seqs_[static_cast<size_t>(s)].active) { continue; }
        SavedRow sr;
        sr.s = s;
        if (!read_seq_bytes_locked(s, sr.c, sr.m, sr.p, err_out)) {
            counters_.mig_failures += 1;
            return RecurrentStatus::TransferFailed;
        }
        sr.csum = hash_seq_payload_locked(sr.c, sr.m, sr.p);
        moved_bytes += sr.c.size() + sr.m.size() + sr.p.size();
        rows.push_back(std::move(sr));
    }
    struct SavedQsa { size_t layer_idx; std::vector<uint8_t> buf; uint64_t csum; };
    std::vector<SavedQsa> saved_qsa;
    sync_gpu_locked();
    for (size_t i = 0; i < layers_.size(); ++i) {
        if (layers_[i].qsa_kpool) {
            const size_t nb = ggml_nbytes(layers_[i].qsa_kpool);
            std::vector<uint8_t> buf(nb);
            ggml_backend_tensor_get(layers_[i].qsa_kpool, buf.data(), 0, nb);
            if (has_remap) {
                const size_t row_bytes = layers_[i].qsa_kpool->nb[1];
                std::vector<uint8_t> dst_buf = buf;
                for (const auto & rm : *qsa_remap) {
                    if (rm.n_rows == 0 || rm.src_slot == rm.dst_slot) { continue; }
                    const size_t src_off = static_cast<size_t>(rm.src_slot) * static_cast<size_t>(qsa_block_size) * row_bytes;
                    const size_t dst_off = static_cast<size_t>(rm.dst_slot) * static_cast<size_t>(qsa_block_size) * row_bytes;
                    const size_t nbytes  = static_cast<size_t>(rm.n_rows) * row_bytes;
                    std::memcpy(dst_buf.data() + dst_off, buf.data() + src_off, nbytes);
                }
                buf = std::move(dst_buf);
            }
            const uint64_t csum = hash_seq_payload_locked(buf, {}, {});
            moved_bytes += nb;
            saved_qsa.push_back({i, std::move(buf), csum});
        }
    }

    std::vector<LayerBufs> new_layers;
    std::vector<BufferHandle> new_handles;
    ggml_context * new_ctx = nullptr;
    uint64_t new_bytes = 0;
    bool new_has_shadow = false;
    if (!allocate_tier_buffers_locked(dst_tier, new_layers, new_handles, new_ctx, new_bytes, err_out, &new_has_shadow, /*allow_gpu_shadow=*/true)) {
        const bool can_retry_no_shadow =
            dst_tier == KvTier::Gpu && cfg_.enable_tx_backups && gpu_backend_ && d2d_backup_env_enabled_ckpt() &&
            (!err_out || err_out->find("overflow") == std::string::npos);
        if (!can_retry_no_shadow ||
            !allocate_tier_buffers_locked(dst_tier, new_layers, new_handles, new_ctx, new_bytes, err_out, &new_has_shadow, /*allow_gpu_shadow=*/false)) {
            counters_.mig_failures += 1;
            return RecurrentStatus::OutOfMemory;
        }
    }

    // Write into destination slab and optionally verify exact byte checksum BEFORE releasing source!
    auto old_layers = std::move(layers_);
    auto old_handles = std::move(handles_);
    ggml_context * old_ctx = ggml_ctx_;
    const KvTier old_tier = active_tier_;
    const uint64_t old_bytes = tier_bytes_;
    const bool old_has_shadow = d2d_backup_active_;

    layers_ = std::move(new_layers);
    handles_ = std::move(new_handles);
    ggml_ctx_ = new_ctx;
    active_tier_ = dst_tier;
    tier_bytes_ = new_bytes;
    d2d_backup_active_ = new_has_shadow;
    tier_epoch_ += 1;
    std::fill(tx_owns_gpu_shadow_.begin(), tx_owns_gpu_shadow_.end(), uint8_t{0});
    std::fill(tx_active_gen_.begin(), tx_active_gen_.end(), uint32_t{0});
    std::fill(tx_active_epoch_.begin(), tx_active_epoch_.end(), uint64_t{0});

    for (const auto & sr : rows) {
        if (!write_seq_bytes_locked(sr.s, sr.c, sr.m, sr.p, err_out)) {
            goto rollback_mig;
        }
        if (verify_checksum) {
            std::vector<uint8_t> vc, vm, vp;
            if (!read_seq_bytes_locked(sr.s, vc, vm, vp, err_out) ||
                hash_seq_payload_locked(vc, vm, vp) != sr.csum) {
                set_err(err_out, "post-migration recurrent state checksum mismatch; source preserved");
                goto rollback_mig;
            }
        }
    }
    for (const auto & sq : saved_qsa) {
        ggml_backend_tensor_set(layers_[sq.layer_idx].qsa_kpool, sq.buf.data(), 0, sq.buf.size());
        if (verify_checksum) {
            std::vector<uint8_t> vbuf(sq.buf.size());
            ggml_backend_tensor_get(layers_[sq.layer_idx].qsa_kpool, vbuf.data(), 0, vbuf.size());
            if (hash_seq_payload_locked(vbuf, {}, {}) != sq.csum) {
                set_err(err_out, "post-migration QSA k-pool checksum mismatch; source preserved");
                goto rollback_mig;
            }
        }
    }

    for (const auto & h : old_handles) {
        if (h.valid() && pool_) { pool_->release(h, nullptr); }
    }
    if (old_ctx) { ggml_free(old_ctx); }
    if (dst_tier == KvTier::Gpu) { counters_.mig_h2d_count += 1; }
    else                         { counters_.mig_d2h_count += 1; }
    counters_.mig_bytes += moved_bytes;
    return RecurrentStatus::Ok;

rollback_mig:
    for (const auto & h : handles_) {
        if (h.valid() && pool_) { pool_->release(h, nullptr); }
    }
    if (ggml_ctx_) { ggml_free(ggml_ctx_); }
    layers_ = std::move(old_layers);
    handles_ = std::move(old_handles);
    ggml_ctx_ = old_ctx;
    active_tier_ = old_tier;
    tier_bytes_ = old_bytes;
    d2d_backup_active_ = old_has_shadow;
    counters_.mig_failures += 1;
    return RecurrentStatus::IntegrityMismatch;
}

#ifdef ZWAAN_ENABLE_TEST_HOOKS
bool RecurrentStateStore::corrupt_seq_byte_for_test(int32_t seq_id, size_t offset) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max) { return false; }
    for (const auto & lb : layers_) {
        if (lb.ssm && offset < lb.ssm_row_bytes) {
            uint8_t b = 0;
            const size_t pos = static_cast<size_t>(seq_id) * lb.ssm_row_bytes + offset;
            ggml_backend_tensor_get(lb.ssm, &b, pos, 1);
            b ^= 0x5Au;
            ggml_backend_tensor_set(lb.ssm, &b, pos, 1);
            return true;
        }
        if (lb.conv && offset < lb.conv_row_bytes) {
            uint8_t b = 0;
            const size_t pos = static_cast<size_t>(seq_id) * lb.conv_row_bytes + offset;
            ggml_backend_tensor_get(lb.conv, &b, pos, 1);
            b ^= 0x5Au;
            ggml_backend_tensor_set(lb.conv, &b, pos, 1);
            return true;
        }
    }
    return false;
}
#endif

RecurrentStats RecurrentStateStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    RecurrentStats s = counters_;
    s.active_tier      = active_tier_;
    s.gpu_bytes_total  = (active_tier_ == KvTier::Gpu)  ? tier_bytes_ : 0;
    s.host_bytes_total = (active_tier_ == KvTier::Host) ? tier_bytes_ : 0;
    s.conv_bytes_seq   = conv_seq_bytes_;
    s.ssm_bytes_seq    = ssm_seq_bytes_;
    s.ple_bytes_seq    = ple_seq_bytes_;
    s.state_bytes_seq  = conv_seq_bytes_ + ssm_seq_bytes_ + ple_seq_bytes_;
    s.qsa_kpool_bytes  = qsa_bytes_;
    s.checkpoint_count = checkpoints_.size();
    s.checkpoint_bytes = checkpoint_bytes_;
    return s;
}

} // namespace zwaan::native
